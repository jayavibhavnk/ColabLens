"""
Vector store (ChromaDB) and metadata store (SQLite) for indexed notebooks.

Two ChromaDB collections:
  - notebook_cells:     one document per code/markdown cell
  - notebook_summaries: one document per notebook (for notebook-level search)

SQLite stores rich metadata, annotations, and the dependency graph.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings

from ..config import cfg
from ..ingestion.parser import ParsedNotebook, CellRecord
from ..ingestion.analyzer import NotebookGraph, CellInfo


class VectorStore:
    def __init__(self):
        cfg.ensure_dirs()
        self._client = chromadb.PersistentClient(
            path=str(cfg.chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.cells = self._client.get_or_create_collection(
            name=cfg.chroma_collection_cells,
            metadata={"hnsw:space": "cosine"},
        )
        self.notebooks = self._client.get_or_create_collection(
            name=cfg.chroma_collection_notebooks,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Upserting
    # ------------------------------------------------------------------
    def upsert_cells(
        self,
        notebook: ParsedNotebook,
        graph: NotebookGraph,
        embeddings: list[list[float]],
    ):
        """Index every non-empty cell from a notebook."""
        ids, docs, metas, embs = [], [], [], []
        embed_idx = 0
        for cell, info in zip(notebook.cells, graph.cell_infos):
            if cell.is_empty:
                continue
            cell_id = f"{notebook.notebook_id}__cell_{cell.cell_index}"
            doc = self._build_cell_document(cell, info, notebook)
            meta = self._build_cell_metadata(cell, info, notebook, graph)

            ids.append(cell_id)
            docs.append(doc)
            metas.append(meta)
            embs.append(embeddings[embed_idx])
            embed_idx += 1

        if ids:
            self.cells.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)

    def upsert_notebook_summary(
        self,
        notebook: ParsedNotebook,
        graph: NotebookGraph,
        summary_text: str,
        embedding: list[float],
    ):
        nb_id = notebook.notebook_id
        meta = {
            "path": notebook.path,
            "filename": notebook.filename,
            "title": notebook.title,
            "num_code_cells": len(notebook.code_cells),
            "num_markdown_cells": len(notebook.markdown_cells),
            "total_code_lines": notebook.total_code_lines,
            "imports": json.dumps(sorted(graph.all_imports)),
            "domains": json.dumps(sorted(graph.all_domains)),
            "purposes": json.dumps(sorted(graph.all_purposes)),
            "kernel": notebook.kernel_name,
            "indexed_at": datetime.utcnow().isoformat(),
        }
        self.notebooks.upsert(
            ids=[nb_id],
            documents=[summary_text],
            metadatas=[meta],
            embeddings=[embedding],
        )

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def search_cells(
        self,
        query_embedding: list[float],
        n_results: int = 15,
        where: Optional[dict] = None,
    ) -> dict:
        kwargs: dict = dict(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where
        return self.cells.query(**kwargs)

    def search_notebooks(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: Optional[dict] = None,
    ) -> dict:
        kwargs: dict = dict(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where
        return self.notebooks.query(**kwargs)

    def get_all_notebooks(self) -> dict:
        return self.notebooks.get(include=["documents", "metadatas"])

    def get_cells_for_notebook(self, notebook_id: str) -> dict:
        return self.cells.get(
            where={"notebook_id": notebook_id},
            include=["documents", "metadatas"],
        )

    def collection_stats(self) -> dict:
        return {
            "total_cells": self.cells.count(),
            "total_notebooks": self.notebooks.count(),
        }

    # ------------------------------------------------------------------
    # Document builders
    # ------------------------------------------------------------------
    @staticmethod
    def _build_cell_document(
        cell: CellRecord, info: CellInfo, notebook: ParsedNotebook
    ) -> str:
        """
        Build a rich text document for embedding.
        Combines source, output summary, and detected purposes for better retrieval.
        """
        parts = [f"[{cell.cell_type.upper()}]"]
        if info.purposes:
            parts.append(f"Purpose: {', '.join(info.purposes)}")
        parts.append(cell.source)
        if cell.outputs_text:
            parts.append(f"Output: {cell.outputs_text[:500]}")
        return "\n".join(parts)

    @staticmethod
    def _build_cell_metadata(
        cell: CellRecord,
        info: CellInfo,
        notebook: ParsedNotebook,
        graph: NotebookGraph,
    ) -> dict:
        deps = graph.dependency_chain(cell.cell_index)
        return {
            "notebook_id": notebook.notebook_id,
            "notebook_title": notebook.title,
            "notebook_path": notebook.path,
            "cell_index": cell.cell_index,
            "cell_type": cell.cell_type,
            "has_error": cell.has_error,
            "execution_count": cell.execution_count or -1,
            "imports": json.dumps(sorted(info.top_level_libs)),
            "defined_names": json.dumps(info.defined_names[:20]),
            "purposes": json.dumps(info.purposes),
            "domains": json.dumps(info.domains),
            "dependency_chain": json.dumps(deps),
            "complexity": info.complexity_score,
            "num_lines": cell.source.count("\n") + 1,
        }


# ======================================================================
# Metadata DB  (SQLite for structured queries, annotations, etc.)
# ======================================================================

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notebooks (
    notebook_id   TEXT PRIMARY KEY,
    path          TEXT,
    filename      TEXT,
    title         TEXT,
    summary       TEXT DEFAULT '',
    tags          TEXT DEFAULT '[]',
    imports       TEXT DEFAULT '[]',
    domains       TEXT DEFAULT '[]',
    purposes      TEXT DEFAULT '[]',
    num_cells     INTEGER DEFAULT 0,
    num_code_cells INTEGER DEFAULT 0,
    total_lines   INTEGER DEFAULT 0,
    quality_score REAL DEFAULT 0,
    indexed_at    TEXT,
    annotated_at  TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS cells (
    cell_id       TEXT PRIMARY KEY,
    notebook_id   TEXT,
    cell_index    INTEGER,
    cell_type     TEXT,
    source        TEXT,
    annotation    TEXT DEFAULT '',
    purposes      TEXT DEFAULT '[]',
    domains       TEXT DEFAULT '[]',
    imports       TEXT DEFAULT '[]',
    defined_names TEXT DEFAULT '[]',
    dependency_chain TEXT DEFAULT '[]',
    complexity    REAL DEFAULT 0,
    FOREIGN KEY (notebook_id) REFERENCES notebooks(notebook_id)
);

CREATE TABLE IF NOT EXISTS annotations (
    annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    notebook_id   TEXT,
    cell_index    INTEGER DEFAULT -1,
    level         TEXT,  -- 'notebook' | 'section' | 'cell'
    content       TEXT,
    created_at    TEXT,
    FOREIGN KEY (notebook_id) REFERENCES notebooks(notebook_id)
);

CREATE INDEX IF NOT EXISTS idx_cells_notebook ON cells(notebook_id);
CREATE INDEX IF NOT EXISTS idx_annotations_notebook ON annotations(notebook_id);
"""


class MetadataDB:
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or cfg.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    def upsert_notebook(self, notebook: ParsedNotebook, graph: NotebookGraph):
        now = datetime.utcnow().isoformat()
        self.conn.execute(
            """INSERT OR REPLACE INTO notebooks
               (notebook_id, path, filename, title, imports, domains, purposes,
                num_cells, num_code_cells, total_lines, indexed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                notebook.notebook_id,
                notebook.path,
                notebook.filename,
                notebook.title,
                json.dumps(sorted(graph.all_imports)),
                json.dumps(sorted(graph.all_domains)),
                json.dumps(sorted(graph.all_purposes)),
                len(notebook.cells),
                len(notebook.code_cells),
                notebook.total_code_lines,
                now,
            ),
        )
        for cell, info in zip(notebook.cells, graph.cell_infos):
            if cell.is_empty:
                continue
            cell_id = f"{notebook.notebook_id}__cell_{cell.cell_index}"
            deps = graph.dependency_chain(cell.cell_index)
            self.conn.execute(
                """INSERT OR REPLACE INTO cells
                   (cell_id, notebook_id, cell_index, cell_type, source,
                    purposes, domains, imports, defined_names, dependency_chain, complexity)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    cell_id,
                    notebook.notebook_id,
                    cell.cell_index,
                    cell.cell_type,
                    cell.source,
                    json.dumps(info.purposes),
                    json.dumps(info.domains),
                    json.dumps(sorted(info.top_level_libs)),
                    json.dumps(info.defined_names[:20]),
                    json.dumps(deps),
                    info.complexity_score,
                ),
            )
        self.conn.commit()

    def update_notebook_annotation(
        self, notebook_id: str, summary: str, tags: list[str], quality_score: float
    ):
        now = datetime.utcnow().isoformat()
        self.conn.execute(
            """UPDATE notebooks SET summary=?, tags=?, quality_score=?, annotated_at=?
               WHERE notebook_id=?""",
            (summary, json.dumps(tags), quality_score, now, notebook_id),
        )
        self.conn.commit()

    def update_cell_annotation(self, cell_id: str, annotation: str):
        self.conn.execute(
            "UPDATE cells SET annotation=? WHERE cell_id=?", (annotation, cell_id)
        )
        self.conn.commit()

    def add_annotation(
        self, notebook_id: str, level: str, content: str, cell_index: int = -1
    ):
        now = datetime.utcnow().isoformat()
        self.conn.execute(
            """INSERT INTO annotations (notebook_id, cell_index, level, content, created_at)
               VALUES (?,?,?,?,?)""",
            (notebook_id, cell_index, level, content, now),
        )
        self.conn.commit()

    def get_notebook(self, notebook_id: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM notebooks WHERE notebook_id=?", (notebook_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_all_notebooks(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM notebooks ORDER BY indexed_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_cells(self, notebook_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM cells WHERE notebook_id=? ORDER BY cell_index",
            (notebook_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_cell_source(self, notebook_id: str, cell_index: int) -> Optional[str]:
        row = self.conn.execute(
            "SELECT source FROM cells WHERE notebook_id=? AND cell_index=?",
            (notebook_id, cell_index),
        ).fetchone()
        return row["source"] if row else None

    def get_annotations(self, notebook_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM annotations WHERE notebook_id=? ORDER BY cell_index",
            (notebook_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_by_import(self, library: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM notebooks WHERE imports LIKE ?",
            (f'%"{library}"%',),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_by_domain(self, domain: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM notebooks WHERE domains LIKE ?",
            (f'%"{domain}"%',),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_by_purpose(self, purpose: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM cells WHERE purposes LIKE ?",
            (f'%"{purpose}"%',),
        ).fetchall()
        return [dict(r) for r in rows]

    def global_stats(self) -> dict:
        nb_count = self.conn.execute("SELECT COUNT(*) FROM notebooks").fetchone()[0]
        cell_count = self.conn.execute("SELECT COUNT(*) FROM cells").fetchone()[0]
        annotated = self.conn.execute(
            "SELECT COUNT(*) FROM notebooks WHERE annotated_at != ''"
        ).fetchone()[0]
        return {
            "notebooks": nb_count,
            "cells": cell_count,
            "annotated_notebooks": annotated,
        }

    def close(self):
        self.conn.close()
