"""
Multi-modal search engine for ColabLens.

Search modes:
  1. Semantic     — natural-language query → find relevant cells/notebooks
  2. Code         — paste a snippet → find similar code you've written before
  3. Generative   — describe what you want → LLM generates ideal code →
                     system finds YOUR existing implementations that match
  4. Filtered     — search by library, domain, purpose, or notebook
  5. Hybrid       — combine semantic + metadata filters
  6. Notebook DNA — find notebooks with a given "fingerprint" (libs + task types)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from openai import OpenAI

from ..config import cfg
from ..indexing.embedder import Embedder
from ..indexing.store import VectorStore, MetadataDB


@dataclass
class SearchResult:
    cell_id: str
    notebook_id: str
    notebook_title: str
    notebook_path: str
    cell_index: int
    cell_type: str
    source: str
    score: float
    purposes: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    dependency_chain: list[int] = field(default_factory=list)
    annotation: str = ""
    match_reason: str = ""


@dataclass
class NotebookResult:
    notebook_id: str
    title: str
    path: str
    summary: str
    score: float
    imports: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    purposes: list[str] = field(default_factory=list)
    num_code_cells: int = 0


@dataclass
class GenerativeSearchResult:
    """Result from generative search — includes the generated code plus matches."""
    generated_code: str
    explanation: str
    matches: list[SearchResult] = field(default_factory=list)


class SearchEngine:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        metadata_db: Optional[MetadataDB] = None,
        api_key: Optional[str] = None,
    ):
        self.embedder = embedder or Embedder(api_key=api_key)
        self.store = vector_store or VectorStore()
        self.db = metadata_db or MetadataDB()
        self.llm = OpenAI(api_key=api_key or cfg.openai_api_key)

    # ------------------------------------------------------------------
    # 1. Semantic search
    # ------------------------------------------------------------------
    def semantic_search(
        self,
        query: str,
        n_results: int = 15,
        cell_type: Optional[str] = None,
    ) -> list[SearchResult]:
        """Natural language → find relevant cells."""
        emb = self.embedder.embed_text(query)
        where = {"cell_type": cell_type} if cell_type else None
        raw = self.store.search_cells(emb, n_results=n_results, where=where)
        return self._parse_cell_results(raw, "semantic match")

    def semantic_search_notebooks(
        self, query: str, n_results: int = 10
    ) -> list[NotebookResult]:
        """Natural language → find relevant notebooks."""
        emb = self.embedder.embed_text(query)
        raw = self.store.search_notebooks(emb, n_results=n_results)
        return self._parse_notebook_results(raw)

    # ------------------------------------------------------------------
    # 2. Code similarity search
    # ------------------------------------------------------------------
    def code_search(
        self, code_snippet: str, n_results: int = 15
    ) -> list[SearchResult]:
        """Paste code → find similar code in your notebooks."""
        emb = self.embedder.embed_text(f"[CODE]\n{code_snippet}")
        raw = self.store.search_cells(
            emb, n_results=n_results, where={"cell_type": "code"}
        )
        return self._parse_cell_results(raw, "code similarity")

    # ------------------------------------------------------------------
    # 3. Generative search (the novel one)
    # ------------------------------------------------------------------
    def generative_search(
        self, description: str, n_results: int = 10
    ) -> GenerativeSearchResult:
        """
        Describe what you want → LLM generates ideal code → finds YOUR
        existing implementations that are similar.

        This bridges the gap between "I know what I want" and "I've probably
        done something like this before but can't find it."
        """
        gen_response = self.llm.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Python code generator. Generate clean, concise code "
                        "for the user's request. Output ONLY the code, no explanation. "
                        "Use common libraries (pandas, sklearn, torch, etc.) as appropriate."
                    ),
                },
                {"role": "user", "content": description},
            ],
            temperature=0.3,
            max_tokens=1500,
        )
        generated_code = gen_response.choices[0].message.content.strip()
        clean_code = generated_code.strip("`").removeprefix("python\n").removeprefix("python\r\n")

        explanation_response = self.llm.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize what this code does in 1-2 sentences.",
                },
                {"role": "user", "content": clean_code},
            ],
            temperature=0.2,
            max_tokens=200,
        )
        explanation = explanation_response.choices[0].message.content.strip()

        emb = self.embedder.embed_text(f"[CODE]\n{clean_code}")
        raw = self.store.search_cells(
            emb, n_results=n_results, where={"cell_type": "code"}
        )
        matches = self._parse_cell_results(raw, "generative match")

        return GenerativeSearchResult(
            generated_code=clean_code,
            explanation=explanation,
            matches=matches,
        )

    # ------------------------------------------------------------------
    # 4. Filtered search
    # ------------------------------------------------------------------
    def search_by_library(self, library: str) -> list[dict]:
        """Find all notebooks using a specific library."""
        return self.db.search_by_import(library)

    def search_by_domain(self, domain: str) -> list[dict]:
        """Find notebooks in a domain (e.g. 'deep-learning', 'web-scraping')."""
        return self.db.search_by_domain(domain)

    def search_by_purpose(self, purpose: str) -> list[dict]:
        """Find cells with a specific purpose (e.g. 'model-training', 'eda')."""
        return self.db.search_by_purpose(purpose)

    # ------------------------------------------------------------------
    # 5. Hybrid search
    # ------------------------------------------------------------------
    def hybrid_search(
        self,
        query: str,
        library: Optional[str] = None,
        domain: Optional[str] = None,
        purpose: Optional[str] = None,
        n_results: int = 15,
    ) -> list[SearchResult]:
        """Combine semantic search with metadata filters."""
        emb = self.embedder.embed_text(query)

        where_clauses = []
        if library:
            where_clauses.append({"imports": {"$contains": f'"{library}"'}})
        if purpose:
            where_clauses.append({"purposes": {"$contains": f'"{purpose}"'}})
        if domain:
            where_clauses.append({"domains": {"$contains": f'"{domain}"'}})

        where = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        raw = self.store.search_cells(emb, n_results=n_results, where=where)
        return self._parse_cell_results(raw, "hybrid match")

    # ------------------------------------------------------------------
    # 6. Notebook DNA search
    # ------------------------------------------------------------------
    def dna_search(
        self,
        libraries: Optional[list[str]] = None,
        domains: Optional[list[str]] = None,
        min_cells: int = 0,
    ) -> list[dict]:
        """Find notebooks by their 'DNA' — combination of libs and domains."""
        all_nbs = self.db.get_all_notebooks()
        results = []
        for nb in all_nbs:
            nb_imports = set(json.loads(nb.get("imports", "[]")))
            nb_domains = set(json.loads(nb.get("domains", "[]")))
            nb_cells = nb.get("num_code_cells", 0)

            if min_cells and nb_cells < min_cells:
                continue

            score = 0.0
            if libraries:
                lib_match = len(set(libraries) & nb_imports)
                score += lib_match / len(libraries)
            if domains:
                dom_match = len(set(domains) & nb_domains)
                score += dom_match / len(domains)

            if score > 0 or (not libraries and not domains):
                nb["match_score"] = round(score, 3)
                results.append(nb)

        results.sort(key=lambda x: x["match_score"], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Natural language Q&A over notebooks
    # ------------------------------------------------------------------
    def ask(self, question: str, n_context: int = 8) -> str:
        """RAG-style Q&A: retrieve relevant cells and answer with LLM."""
        results = self.semantic_search(question, n_results=n_context)
        if not results:
            return "No indexed notebooks found. Please index some notebooks first."

        context_parts = []
        for r in results:
            header = f"--- {r.notebook_title} | Cell {r.cell_index} ({', '.join(r.purposes) or r.cell_type}) ---"
            context_parts.append(f"{header}\n{r.source}")

        context = "\n\n".join(context_parts)

        response = self.llm.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are ColabLens, an assistant that answers questions about "
                        "the user's Colab notebooks. Use the provided notebook excerpts "
                        "to answer. Cite which notebook(s) the answer comes from. "
                        "If the answer isn't in the context, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context from notebooks:\n\n{context}\n\nQuestion: {question}",
                },
            ],
            temperature=0.3,
            max_tokens=1500,
        )
        return response.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Result parsers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_cell_results(raw: dict, reason: str) -> list[SearchResult]:
        results = []
        if not raw.get("ids") or not raw["ids"][0]:
            return results

        for i, cell_id in enumerate(raw["ids"][0]):
            meta = raw["metadatas"][0][i]
            doc = raw["documents"][0][i]
            dist = raw["distances"][0][i]
            score = max(0, 1 - dist)

            results.append(
                SearchResult(
                    cell_id=cell_id,
                    notebook_id=meta.get("notebook_id", ""),
                    notebook_title=meta.get("notebook_title", ""),
                    notebook_path=meta.get("notebook_path", ""),
                    cell_index=meta.get("cell_index", 0),
                    cell_type=meta.get("cell_type", ""),
                    source=doc,
                    score=score,
                    purposes=json.loads(meta.get("purposes", "[]")),
                    domains=json.loads(meta.get("domains", "[]")),
                    dependency_chain=json.loads(meta.get("dependency_chain", "[]")),
                    match_reason=reason,
                )
            )
        return results

    @staticmethod
    def _parse_notebook_results(raw: dict) -> list[NotebookResult]:
        results = []
        if not raw.get("ids") or not raw["ids"][0]:
            return results
        for i, nb_id in enumerate(raw["ids"][0]):
            meta = raw["metadatas"][0][i]
            doc = raw["documents"][0][i]
            dist = raw["distances"][0][i]
            score = max(0, 1 - dist)
            results.append(
                NotebookResult(
                    notebook_id=nb_id,
                    title=meta.get("title", ""),
                    path=meta.get("path", ""),
                    summary=doc,
                    score=score,
                    imports=json.loads(meta.get("imports", "[]")),
                    domains=json.loads(meta.get("domains", "[]")),
                    purposes=json.loads(meta.get("purposes", "[]")),
                    num_code_cells=meta.get("num_code_cells", 0),
                )
            )
        return results
