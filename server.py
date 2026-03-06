"""
ColabLens — FastAPI backend.

Serves the web UI and exposes API endpoints for all notebook operations.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from colab_lens.config import cfg
from colab_lens.ingestion.parser import NotebookParser
from colab_lens.ingestion.analyzer import CellAnalyzer
from colab_lens.indexing.embedder import Embedder
from colab_lens.indexing.store import VectorStore, MetadataDB
from colab_lens.search.engine import SearchEngine
from colab_lens.search.extractor import SnippetExtractor
from colab_lens.annotation.annotator import AutoAnnotator

cfg.ensure_dirs()

app = FastAPI(title="ColabLens", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
_embedder: Optional[Embedder] = None
_store: Optional[VectorStore] = None
_db: Optional[MetadataDB] = None
_engine: Optional[SearchEngine] = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def get_db() -> MetadataDB:
    global _db
    if _db is None:
        _db = MetadataDB()
    return _db


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine(get_embedder(), get_store(), get_db())
    return _engine


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str
    n_results: int = 15
    cell_type: Optional[str] = None


class CodeSearchRequest(BaseModel):
    code: str
    n_results: int = 15


class GenerativeRequest(BaseModel):
    description: str
    n_results: int = 10


class HybridRequest(BaseModel):
    query: str
    library: Optional[str] = None
    domain: Optional[str] = None
    purpose: Optional[str] = None
    n_results: int = 15


class DNARequest(BaseModel):
    libraries: Optional[list[str]] = None
    domains: Optional[list[str]] = None
    min_cells: int = 0


class AskRequest(BaseModel):
    question: str


class ExtractRequest(BaseModel):
    notebook_id: str
    cell_index: int


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(BASE / "templates" / "index.html")


# ---------------------------------------------------------------------------
# API: Stats
# ---------------------------------------------------------------------------
@app.get("/api/stats")
async def api_stats():
    store = get_store()
    db = get_db()
    vector = store.collection_stats()
    meta = db.global_stats()

    all_nbs = db.get_all_notebooks()
    all_domains: dict[str, int] = {}
    all_libs: dict[str, int] = {}
    for nb in all_nbs:
        for d in json.loads(nb.get("domains", "[]")):
            all_domains[d] = all_domains.get(d, 0) + 1
        for lib in json.loads(nb.get("imports", "[]")):
            all_libs[lib] = all_libs.get(lib, 0) + 1

    sorted_libs = dict(sorted(all_libs.items(), key=lambda x: x[1], reverse=True)[:25])
    sorted_domains = dict(sorted(all_domains.items(), key=lambda x: x[1], reverse=True))

    return {
        **vector,
        **meta,
        "domain_distribution": sorted_domains,
        "library_usage": sorted_libs,
    }


# ---------------------------------------------------------------------------
# API: Notebooks
# ---------------------------------------------------------------------------
@app.get("/api/notebooks")
async def api_list_notebooks():
    db = get_db()
    nbs = db.get_all_notebooks()
    for nb in nbs:
        for field in ("tags", "imports", "domains", "purposes"):
            val = nb.get(field, "[]")
            if isinstance(val, str):
                nb[field] = json.loads(val)
    return {"notebooks": nbs}


@app.get("/api/notebooks/{notebook_id}")
async def api_get_notebook(notebook_id: str):
    db = get_db()
    nb = db.get_notebook(notebook_id)
    if not nb:
        raise HTTPException(404, "Notebook not found")
    cells = db.get_cells(notebook_id)
    annotations = db.get_annotations(notebook_id)

    for field in ("tags", "imports", "domains", "purposes"):
        val = nb.get(field, "[]")
        if isinstance(val, str):
            nb[field] = json.loads(val)

    for c in cells:
        for field in ("purposes", "domains", "imports", "defined_names", "dependency_chain"):
            val = c.get(field, "[]")
            if isinstance(val, str):
                c[field] = json.loads(val)

    return {"notebook": nb, "cells": cells, "annotations": annotations}


# ---------------------------------------------------------------------------
# API: Upload & Index
# ---------------------------------------------------------------------------
@app.post("/api/upload")
async def api_upload(files: list[UploadFile] = File(...)):
    cfg.ensure_dirs()
    results = []
    for f in files:
        if not f.filename or not f.filename.endswith(".ipynb"):
            results.append({"filename": f.filename, "status": "skipped", "reason": "not .ipynb"})
            continue
        save_path = cfg.notebooks_dir / f.filename
        content = await f.read()
        save_path.write_bytes(content)
        try:
            result = _index_single(str(save_path))
            results.append({**result, "filename": f.filename})
        except Exception as e:
            results.append({"filename": f.filename, "status": "error", "error": str(e)})
    return {"results": results}


def _index_single(path: str) -> dict:
    parser = NotebookParser()
    analyzer = CellAnalyzer()
    embedder = get_embedder()
    store = get_store()
    db = get_db()

    parsed = parser.parse_file(path)
    graph = analyzer.analyze(parsed)

    cell_texts = []
    for cell, info in zip(parsed.cells, graph.cell_infos):
        if cell.is_empty:
            continue
        doc = VectorStore._build_cell_document(cell, info, parsed)
        cell_texts.append(doc)

    if not cell_texts:
        return {"status": "skipped", "reason": "no non-empty cells"}

    embeddings = embedder.embed_texts(cell_texts)
    store.upsert_cells(parsed, graph, embeddings)

    summary_parts = [
        f"Title: {parsed.title}",
        f"Libraries: {', '.join(sorted(graph.all_imports))}",
        f"Domains: {', '.join(sorted(graph.all_domains))}",
        f"Tasks: {', '.join(sorted(graph.all_purposes))}",
        f"Code cells: {len(parsed.code_cells)}, Lines: {parsed.total_code_lines}",
    ]
    for cell in parsed.markdown_cells[:3]:
        summary_parts.append(cell.source[:200])
    summary_text = "\n".join(summary_parts)
    summary_emb = embedder.embed_text(summary_text)
    store.upsert_notebook_summary(parsed, graph, summary_text, summary_emb)

    db.upsert_notebook(parsed, graph)

    return {
        "status": "indexed",
        "notebook_id": parsed.notebook_id,
        "title": parsed.title,
        "cells_indexed": len(cell_texts),
        "imports": sorted(graph.all_imports),
        "domains": sorted(graph.all_domains),
    }


# ---------------------------------------------------------------------------
# API: Search
# ---------------------------------------------------------------------------
@app.post("/api/search/semantic")
async def api_semantic(req: SearchRequest):
    engine = get_engine()
    results = engine.semantic_search(req.query, n_results=req.n_results, cell_type=req.cell_type)
    return {"results": [_serialize_result(r) for r in results]}


@app.post("/api/search/code")
async def api_code_search(req: CodeSearchRequest):
    engine = get_engine()
    results = engine.code_search(req.code, n_results=req.n_results)
    return {"results": [_serialize_result(r) for r in results]}


@app.post("/api/search/generative")
async def api_generative(req: GenerativeRequest):
    engine = get_engine()
    result = engine.generative_search(req.description, n_results=req.n_results)
    return {
        "generated_code": result.generated_code,
        "explanation": result.explanation,
        "matches": [_serialize_result(r) for r in result.matches],
    }


@app.post("/api/search/hybrid")
async def api_hybrid(req: HybridRequest):
    engine = get_engine()
    results = engine.hybrid_search(
        req.query,
        library=req.library,
        domain=req.domain,
        purpose=req.purpose,
        n_results=req.n_results,
    )
    return {"results": [_serialize_result(r) for r in results]}


@app.post("/api/search/dna")
async def api_dna(req: DNARequest):
    engine = get_engine()
    results = engine.dna_search(
        libraries=req.libraries, domains=req.domains, min_cells=req.min_cells
    )
    for r in results:
        for field in ("tags", "imports", "domains", "purposes"):
            val = r.get(field, "[]")
            if isinstance(val, str):
                r[field] = json.loads(val)
    return {"results": results}


@app.post("/api/search/ask")
async def api_ask(req: AskRequest):
    engine = get_engine()
    answer = engine.ask(req.question)
    return {"answer": answer}


# ---------------------------------------------------------------------------
# API: Annotate
# ---------------------------------------------------------------------------
@app.post("/api/annotate/{notebook_id}")
async def api_annotate(notebook_id: str):
    db = get_db()
    nb_meta = db.get_notebook(notebook_id)
    if not nb_meta:
        raise HTTPException(404, "Notebook not found")
    parsed = NotebookParser.parse_file(nb_meta["path"])
    graph = CellAnalyzer().analyze(parsed)
    annotator = AutoAnnotator(db=db)
    result = annotator.annotate_notebook(parsed, graph)
    return {"result": result}


@app.post("/api/annotate/all")
async def api_annotate_all():
    db = get_db()
    all_nbs = db.get_all_notebooks()
    unannotated = [nb for nb in all_nbs if not nb.get("annotated_at")]
    results = []
    for nb_meta in unannotated:
        try:
            parsed = NotebookParser.parse_file(nb_meta["path"])
            graph = CellAnalyzer().analyze(parsed)
            annotator = AutoAnnotator(db=db)
            annotator.annotate_notebook(parsed, graph)
            results.append({"filename": nb_meta["filename"], "status": "ok"})
        except Exception as e:
            results.append({"filename": nb_meta["filename"], "status": "error", "error": str(e)})
    return {"results": results, "total": len(unannotated)}


# ---------------------------------------------------------------------------
# API: Extract
# ---------------------------------------------------------------------------
@app.post("/api/extract")
async def api_extract(req: ExtractRequest):
    extractor = SnippetExtractor(get_db())
    result = extractor.extract_runnable(req.notebook_id, req.cell_index)
    return result


# ---------------------------------------------------------------------------
# API: Clear
# ---------------------------------------------------------------------------
@app.post("/api/clear")
async def api_clear():
    global _embedder, _store, _db, _engine
    _embedder = _store = _db = _engine = None
    if cfg.chroma_dir.exists():
        shutil.rmtree(cfg.chroma_dir)
    if cfg.db_path.exists():
        cfg.db_path.unlink()
    cache_dir = cfg.index_dir / "embed_cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cfg.ensure_dirs()
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _serialize_result(r) -> dict:
    source = r.source
    for prefix in ("[CODE]\n", "[MARKDOWN]\n"):
        if source.startswith(prefix):
            source = source[len(prefix):]
    if source.startswith("Purpose:"):
        nl = source.find("\n")
        source = source[nl + 1:] if nl > 0 else source

    return {
        "cell_id": r.cell_id,
        "notebook_id": r.notebook_id,
        "notebook_title": r.notebook_title,
        "notebook_path": r.notebook_path,
        "cell_index": r.cell_index,
        "cell_type": r.cell_type,
        "source": source.strip(),
        "score": round(r.score, 4),
        "purposes": r.purposes,
        "domains": r.domains,
        "dependency_chain": r.dependency_chain,
        "match_reason": r.match_reason,
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
