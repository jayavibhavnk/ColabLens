"""
High-level pipeline: orchestrates ingestion → analysis → embedding → indexing → annotation.
Used by both the CLI and the Streamlit app.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .config import cfg
from .ingestion.parser import NotebookParser
from .ingestion.analyzer import CellAnalyzer
from .indexing.embedder import Embedder
from .indexing.store import VectorStore, MetadataDB
from .annotation.annotator import AutoAnnotator

console = Console()


class Pipeline:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or cfg.openai_api_key
        cfg.ensure_dirs()
        self.parser = NotebookParser()
        self.analyzer = CellAnalyzer()
        self.embedder = Embedder(api_key=self.api_key)
        self.store = VectorStore()
        self.db = MetadataDB()
        self.annotator = AutoAnnotator(api_key=self.api_key, db=self.db)

    def index_notebook(self, path: str | Path, annotate: bool = False) -> dict:
        """Full pipeline for a single notebook."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Notebook not found: {path}")

        parsed = self.parser.parse_file(str(path))
        graph = self.analyzer.analyze(parsed)

        cell_texts = []
        for cell, info in zip(parsed.cells, graph.cell_infos):
            if cell.is_empty:
                continue
            doc = VectorStore._build_cell_document(cell, info, parsed)
            cell_texts.append(doc)

        if not cell_texts:
            return {"status": "skipped", "reason": "no non-empty cells"}

        embeddings = self.embedder.embed_texts(cell_texts)
        self.store.upsert_cells(parsed, graph, embeddings)

        summary_parts = [
            f"Title: {parsed.title}",
            f"Libraries: {', '.join(sorted(graph.all_imports))}",
            f"Domains: {', '.join(sorted(graph.all_domains))}",
            f"Tasks: {', '.join(sorted(graph.all_purposes))}",
        ]
        summary_text = "\n".join(summary_parts)
        summary_emb = self.embedder.embed_text(summary_text)
        self.store.upsert_notebook_summary(parsed, graph, summary_text, summary_emb)

        self.db.upsert_notebook(parsed, graph)

        annotation_result = None
        if annotate:
            annotation_result = self.annotator.annotate_notebook(parsed, graph)

        return {
            "status": "indexed",
            "notebook_id": parsed.notebook_id,
            "title": parsed.title,
            "cells_indexed": len(cell_texts),
            "imports": sorted(graph.all_imports),
            "domains": sorted(graph.all_domains),
            "annotated": annotate,
            "annotation": annotation_result,
        }

    def index_directory(
        self, directory: str | Path, annotate: bool = False, recursive: bool = True
    ) -> list[dict]:
        directory = Path(directory)
        pattern = "**/*.ipynb" if recursive else "*.ipynb"
        notebooks = sorted(directory.glob(pattern))

        results = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("Indexing notebooks...", total=len(notebooks))
            for nb_path in notebooks:
                if ".ipynb_checkpoints" in str(nb_path):
                    progress.advance(task)
                    continue
                try:
                    result = self.index_notebook(nb_path, annotate=annotate)
                    console.print(f"  [green]✓[/] {nb_path.name} — {result.get('title', '')}")
                    results.append(result)
                except Exception as e:
                    console.print(f"  [red]✗[/] {nb_path.name} — {e}")
                    results.append({"status": "error", "path": str(nb_path), "error": str(e)})
                progress.advance(task)

        indexed = sum(1 for r in results if r.get("status") == "indexed")
        console.print(f"\n[bold green]Done![/] Indexed {indexed}/{len(notebooks)} notebooks.")
        return results

    def index_from_drive(
        self,
        credentials_path: Optional[str] = None,
        max_notebooks: int = 500,
        annotate: bool = False,
    ) -> list[dict]:
        from .ingestion.drive import DriveConnector

        connector = DriveConnector(credentials_path)
        console.print("[bold]Authenticating with Google Drive...[/]")
        connector.authenticate()
        console.print("[green]Authenticated![/]")

        console.print("[bold]Listing Colab notebooks...[/]")
        files = connector.list_colab_notebooks(max_results=max_notebooks)
        console.print(f"Found [bold]{len(files)}[/] notebooks")

        console.print("[bold]Downloading...[/]")
        paths = connector.download_all(max_notebooks=max_notebooks)
        console.print(f"Downloaded [bold]{len(paths)}[/] notebooks to {cfg.notebooks_dir}")

        results = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("Indexing...", total=len(paths))
            for p in paths:
                try:
                    result = self.index_notebook(p, annotate=annotate)
                    console.print(f"  [green]✓[/] {p.name}")
                    results.append(result)
                except Exception as e:
                    console.print(f"  [red]✗[/] {p.name} — {e}")
                    results.append({"status": "error", "path": str(p), "error": str(e)})
                progress.advance(task)

        indexed = sum(1 for r in results if r.get("status") == "indexed")
        console.print(f"\n[bold green]Done![/] Indexed {indexed}/{len(paths)} notebooks.")
        return results

    def annotate_all(self) -> int:
        """Annotate all indexed but unannotated notebooks."""
        all_nbs = self.db.get_all_notebooks()
        unannotated = [nb for nb in all_nbs if not nb.get("annotated_at")]
        console.print(f"Found {len(unannotated)} unannotated notebooks")

        count = 0
        for nb_meta in unannotated:
            try:
                parsed = self.parser.parse_file(nb_meta["path"])
                graph = self.analyzer.analyze(parsed)
                self.annotator.annotate_notebook(parsed, graph)
                console.print(f"  [green]✓[/] {nb_meta['filename']}")
                count += 1
            except Exception as e:
                console.print(f"  [red]✗[/] {nb_meta['filename']} — {e}")

        console.print(f"\n[bold green]Annotated {count} notebooks.[/]")
        return count

    def stats(self) -> dict:
        vector_stats = self.store.collection_stats()
        db_stats = self.db.global_stats()
        return {**vector_stats, **db_stats}
