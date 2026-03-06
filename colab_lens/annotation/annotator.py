"""
Auto-annotation engine: uses LLM to generate rich, multi-level annotations
for notebooks that have little or no documentation.

Annotation levels:
  - Notebook-level: title, summary, tags, quality score
  - Section-level:  groups of related cells get a header description
  - Cell-level:     short inline annotations for key cells
"""

from __future__ import annotations

import json
from typing import Optional

from openai import OpenAI

from ..config import cfg
from ..ingestion.parser import ParsedNotebook
from ..ingestion.analyzer import NotebookGraph
from ..indexing.store import MetadataDB


class AutoAnnotator:
    def __init__(self, api_key: Optional[str] = None, db: Optional[MetadataDB] = None):
        self.llm = OpenAI(api_key=api_key or cfg.openai_api_key)
        self.db = db or MetadataDB()

    # ------------------------------------------------------------------
    # Full notebook annotation pipeline
    # ------------------------------------------------------------------
    def annotate_notebook(
        self, notebook: ParsedNotebook, graph: NotebookGraph
    ) -> dict:
        """Run the full annotation pipeline and persist results."""
        nb_annotation = self._annotate_notebook_level(notebook, graph)
        cell_annotations = self._annotate_cells(notebook, graph)
        section_annotations = self._annotate_sections(notebook, graph)

        self.db.update_notebook_annotation(
            notebook.notebook_id,
            summary=nb_annotation["summary"],
            tags=nb_annotation["tags"],
            quality_score=nb_annotation["quality_score"],
        )

        self.db.add_annotation(
            notebook.notebook_id, "notebook", json.dumps(nb_annotation)
        )

        for cell_ann in cell_annotations:
            cell_id = f"{notebook.notebook_id}__cell_{cell_ann['cell_index']}"
            self.db.update_cell_annotation(cell_id, cell_ann["annotation"])
            self.db.add_annotation(
                notebook.notebook_id,
                "cell",
                cell_ann["annotation"],
                cell_index=cell_ann["cell_index"],
            )

        for sec_ann in section_annotations:
            self.db.add_annotation(
                notebook.notebook_id,
                "section",
                json.dumps(sec_ann),
                cell_index=sec_ann.get("start_cell", -1),
            )

        return {
            "notebook": nb_annotation,
            "cells": cell_annotations,
            "sections": section_annotations,
        }

    # ------------------------------------------------------------------
    # Notebook-level
    # ------------------------------------------------------------------
    def _annotate_notebook_level(
        self, notebook: ParsedNotebook, graph: NotebookGraph
    ) -> dict:
        code_preview = self._build_notebook_preview(notebook, max_cells=15)

        prompt = f"""Analyze this Jupyter/Colab notebook and provide structured annotation.

Notebook filename: {notebook.filename}
Current title: {notebook.title}
Libraries used: {', '.join(sorted(graph.all_imports))}
Detected domains: {', '.join(sorted(graph.all_domains))}
Detected purposes: {', '.join(sorted(graph.all_purposes))}
Code cells: {len(notebook.code_cells)}, Markdown cells: {len(notebook.markdown_cells)}

Code preview (first cells):
{code_preview}

Return valid JSON with these fields:
{{
  "title": "A clear, descriptive title for this notebook (max 80 chars)",
  "summary": "2-4 sentence summary of what this notebook does, what data/models it uses, and its purpose",
  "tags": ["tag1", "tag2", ...],  // 3-8 descriptive tags
  "category": "one of: data-analysis, machine-learning, deep-learning, nlp, computer-vision, web-scraping, api-integration, data-engineering, tutorial, experiment, utility, other",
  "quality_score": 0.0-1.0,  // based on code quality, documentation, completeness
  "key_findings": "Brief note on any visible results/outputs (or 'N/A')"
}}"""

        response = self.llm.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "You annotate Jupyter notebooks. Always return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=800,
            response_format={"type": "json_object"},
        )

        try:
            result = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            result = {
                "title": notebook.title,
                "summary": "Auto-annotation failed",
                "tags": [],
                "category": "other",
                "quality_score": 0.0,
                "key_findings": "N/A",
            }

        result.setdefault("quality_score", 0.5)
        if isinstance(result["quality_score"], str):
            try:
                result["quality_score"] = float(result["quality_score"])
            except ValueError:
                result["quality_score"] = 0.5

        return result

    # ------------------------------------------------------------------
    # Cell-level
    # ------------------------------------------------------------------
    def _annotate_cells(
        self, notebook: ParsedNotebook, graph: NotebookGraph
    ) -> list[dict]:
        significant_cells = []
        for cell, info in zip(notebook.cells, graph.cell_infos):
            if cell.cell_type != "code" or cell.is_empty:
                continue
            if info.complexity_score > 0.15 or info.function_defs or info.class_defs:
                significant_cells.append((cell, info))

        if not significant_cells:
            return []

        batch_size = cfg.annotation_batch_size
        all_annotations = []

        for start in range(0, len(significant_cells), batch_size):
            batch = significant_cells[start : start + batch_size]
            cells_text = []
            for cell, info in batch:
                cells_text.append(
                    f"CELL {cell.cell_index}:\n"
                    f"Purposes: {', '.join(info.purposes) or 'unknown'}\n"
                    f"```\n{cell.source[:800]}\n```"
                )

            prompt = f"""For each code cell below, write a SHORT annotation (1 sentence, max 15 words) describing what it does. Focus on the WHAT, not the HOW.

{chr(10).join(cells_text)}

Return valid JSON: {{ "annotations": [ {{ "cell_index": N, "annotation": "..." }}, ... ] }}"""

            response = self.llm.chat.completions.create(
                model=cfg.chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You annotate code cells concisely. Return valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )

            try:
                parsed = json.loads(response.choices[0].message.content)
                all_annotations.extend(parsed.get("annotations", []))
            except json.JSONDecodeError:
                continue

        return all_annotations

    # ------------------------------------------------------------------
    # Section-level
    # ------------------------------------------------------------------
    def _annotate_sections(
        self, notebook: ParsedNotebook, graph: NotebookGraph
    ) -> list[dict]:
        """Group consecutive cells into logical sections and label them."""
        if len(notebook.code_cells) < 3:
            return []

        purpose_sequence = []
        for cell, info in zip(notebook.cells, graph.cell_infos):
            if cell.is_empty:
                continue
            purposes = info.purposes if info.purposes else [cell.cell_type]
            purpose_sequence.append(
                {"cell_index": cell.cell_index, "purposes": purposes, "type": cell.cell_type}
            )

        prompt = f"""Given these notebook cells in order, group them into logical SECTIONS.
Each section should be a coherent phase (e.g., "Setup & Imports", "Data Loading", "Preprocessing", "Model Training", "Evaluation", "Visualization").

Cells:
{json.dumps(purpose_sequence, indent=2)}

Return valid JSON:
{{ "sections": [
    {{ "title": "Section Name", "start_cell": N, "end_cell": M, "description": "What this section does (1 sentence)" }},
    ...
] }}"""

        response = self.llm.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "You identify logical sections in notebooks. Return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=800,
            response_format={"type": "json_object"},
        )

        try:
            parsed = json.loads(response.choices[0].message.content)
            return parsed.get("sections", [])
        except json.JSONDecodeError:
            return []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_notebook_preview(notebook: ParsedNotebook, max_cells: int = 15) -> str:
        parts = []
        shown = 0
        for cell in notebook.cells:
            if cell.is_empty:
                continue
            if shown >= max_cells:
                parts.append(f"... ({len(notebook.cells) - shown} more cells) ...")
                break
            tag = "CODE" if cell.cell_type == "code" else "MD"
            source = cell.source[:400]
            if len(cell.source) > 400:
                source += "\n... (truncated)"
            parts.append(f"[{tag} Cell {cell.cell_index}]\n{source}")
            shown += 1
        return "\n\n".join(parts)
