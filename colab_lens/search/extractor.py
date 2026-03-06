"""
Smart snippet extraction — given a target cell, trace its dependency chain
and produce a minimal, runnable script or notebook.
"""

from __future__ import annotations

import json
from typing import Optional

from ..indexing.store import MetadataDB


class SnippetExtractor:
    """Extract minimal runnable code from a notebook given a target cell."""

    def __init__(self, db: Optional[MetadataDB] = None):
        self.db = db or MetadataDB()

    def extract_runnable(
        self, notebook_id: str, target_cell_index: int
    ) -> dict:
        """
        Returns the minimal set of cells needed to run the target cell,
        ordered by execution sequence.
        """
        all_cells = self.db.get_cells(notebook_id)
        if not all_cells:
            return {"cells": [], "script": "", "error": "Notebook not found"}

        cell_map = {c["cell_index"]: c for c in all_cells}

        target = cell_map.get(target_cell_index)
        if not target:
            return {"cells": [], "script": "", "error": "Cell not found"}

        chain = json.loads(target.get("dependency_chain", "[]"))
        if not chain:
            chain = [target_cell_index]

        ordered_cells = []
        for idx in sorted(chain):
            if idx in cell_map:
                ordered_cells.append(cell_map[idx])

        script_lines = []
        for c in ordered_cells:
            if c["cell_type"] == "code":
                script_lines.append(f"# --- Cell {c['cell_index']} ---")
                script_lines.append(c["source"])
                script_lines.append("")

        return {
            "cells": ordered_cells,
            "script": "\n".join(script_lines),
            "chain_length": len(ordered_cells),
            "target_cell": target_cell_index,
        }

    def extract_all_imports(self, notebook_id: str) -> str:
        """Extract a deduplicated import block for a notebook."""
        all_cells = self.db.get_cells(notebook_id)
        import_lines = set()
        for c in all_cells:
            if c["cell_type"] != "code":
                continue
            for line in c["source"].split("\n"):
                stripped = line.strip()
                if stripped.startswith(("import ", "from ")):
                    import_lines.add(stripped)
        return "\n".join(sorted(import_lines))

    def cells_by_purpose(self, notebook_id: str, purpose: str) -> list[dict]:
        """Get all cells in a notebook that match a purpose."""
        all_cells = self.db.get_cells(notebook_id)
        matched = []
        for c in all_cells:
            purposes = json.loads(c.get("purposes", "[]"))
            if purpose in purposes:
                matched.append(c)
        return matched
