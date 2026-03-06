"""Parse .ipynb files into structured representations."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import nbformat


@dataclass
class CellRecord:
    """A single notebook cell with all extracted information."""

    cell_index: int
    cell_type: str  # "code" | "markdown" | "raw"
    source: str
    outputs_text: str = ""
    outputs_images: list[str] = field(default_factory=list)
    execution_count: Optional[int] = None
    has_error: bool = False
    error_text: str = ""

    @property
    def content_hash(self) -> str:
        return hashlib.md5(self.source.encode()).hexdigest()

    @property
    def is_empty(self) -> bool:
        return len(self.source.strip()) == 0


@dataclass
class ParsedNotebook:
    """Fully parsed notebook."""

    path: str
    filename: str
    title: str
    cells: list[CellRecord] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    kernel_name: str = ""
    language: str = "python"

    @property
    def notebook_id(self) -> str:
        return hashlib.md5(self.path.encode()).hexdigest()

    @property
    def code_cells(self) -> list[CellRecord]:
        return [c for c in self.cells if c.cell_type == "code" and not c.is_empty]

    @property
    def markdown_cells(self) -> list[CellRecord]:
        return [c for c in self.cells if c.cell_type == "markdown" and not c.is_empty]

    @property
    def total_code_lines(self) -> int:
        return sum(c.source.count("\n") + 1 for c in self.code_cells)


class NotebookParser:
    """Parse Jupyter/Colab .ipynb files."""

    @staticmethod
    def parse_file(path: str | Path) -> ParsedNotebook:
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        return NotebookParser._parse_nb(nb, str(path))

    @staticmethod
    def parse_json(raw_json: dict, virtual_path: str) -> ParsedNotebook:
        nb = nbformat.from_dict(raw_json)
        return NotebookParser._parse_nb(nb, virtual_path)

    @staticmethod
    def _parse_nb(nb: nbformat.NotebookNode, path: str) -> ParsedNotebook:
        kernel = nb.metadata.get("kernelspec", {})
        language = nb.metadata.get("language_info", {}).get("name", "python")

        title = NotebookParser._infer_title(nb, path)

        cells: list[CellRecord] = []
        for idx, cell in enumerate(nb.cells):
            rec = NotebookParser._parse_cell(idx, cell)
            cells.append(rec)

        return ParsedNotebook(
            path=path,
            filename=Path(path).name,
            title=title,
            cells=cells,
            metadata=dict(nb.metadata),
            kernel_name=kernel.get("display_name", ""),
            language=language,
        )

    @staticmethod
    def _infer_title(nb: nbformat.NotebookNode, path: str) -> str:
        for cell in nb.cells[:3]:
            if cell.cell_type == "markdown":
                for line in cell.source.split("\n"):
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        return stripped.lstrip("#").strip()
                    if stripped and len(stripped) > 5:
                        return stripped[:120]
        name = Path(path).stem
        if name.startswith("Untitled") or name.startswith("Copy of"):
            return name
        return name.replace("_", " ").replace("-", " ").title()

    @staticmethod
    def _parse_cell(idx: int, cell: nbformat.NotebookNode) -> CellRecord:
        outputs_text = ""
        outputs_images: list[str] = []
        has_error = False
        error_text = ""

        if cell.cell_type == "code":
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    outputs_text += out.get("text", "")
                elif out.get("output_type") in ("execute_result", "display_data"):
                    data = out.get("data", {})
                    if "text/plain" in data:
                        txt = data["text/plain"]
                        if isinstance(txt, list):
                            txt = "".join(txt)
                        outputs_text += txt + "\n"
                    if "image/png" in data:
                        outputs_images.append(data["image/png"][:80] + "...")
                elif out.get("output_type") == "error":
                    has_error = True
                    tb = out.get("traceback", [])
                    error_text = "\n".join(tb)[:500]

        return CellRecord(
            cell_index=idx,
            cell_type=cell.cell_type,
            source=cell.source,
            outputs_text=outputs_text[:2000],
            outputs_images=outputs_images,
            execution_count=cell.get("execution_count"),
            has_error=has_error,
            error_text=error_text,
        )
