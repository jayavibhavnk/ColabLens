"""
AST-based cell analysis: dependency graphs, code fingerprinting, and pattern detection.

This is the intelligence layer that makes ColabLens novel — it understands the
*execution flow* of a notebook, not just the text content.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

from .parser import CellRecord, ParsedNotebook


# ---------------------------------------------------------------------------
# Known library → task-domain mappings
# ---------------------------------------------------------------------------
LIBRARY_DOMAINS: dict[str, list[str]] = {
    "sklearn": ["machine-learning", "data-science"],
    "tensorflow": ["deep-learning", "neural-networks"],
    "keras": ["deep-learning", "neural-networks"],
    "torch": ["deep-learning", "neural-networks"],
    "pytorch": ["deep-learning", "neural-networks"],
    "transformers": ["nlp", "deep-learning", "huggingface"],
    "pandas": ["data-analysis", "tabular"],
    "numpy": ["numerical", "data-science"],
    "matplotlib": ["visualization", "plotting"],
    "seaborn": ["visualization", "plotting"],
    "plotly": ["visualization", "interactive-plots"],
    "cv2": ["computer-vision", "image-processing"],
    "PIL": ["image-processing"],
    "nltk": ["nlp", "text-processing"],
    "spacy": ["nlp", "text-processing"],
    "scrapy": ["web-scraping"],
    "beautifulsoup4": ["web-scraping"],
    "bs4": ["web-scraping"],
    "requests": ["http", "api"],
    "fastapi": ["web-api"],
    "flask": ["web-api"],
    "sqlalchemy": ["database"],
    "langchain": ["llm", "rag"],
    "openai": ["llm", "ai"],
    "gradio": ["demo", "ui"],
    "streamlit": ["demo", "ui"],
    "xgboost": ["machine-learning", "boosting"],
    "lightgbm": ["machine-learning", "boosting"],
    "scipy": ["scientific-computing"],
    "statsmodels": ["statistics"],
    "gym": ["reinforcement-learning"],
    "stable_baselines3": ["reinforcement-learning"],
    "diffusers": ["generative-ai", "diffusion"],
    "datasets": ["huggingface", "data"],
    "evaluate": ["huggingface", "metrics"],
    "accelerate": ["huggingface", "training"],
    "peft": ["huggingface", "fine-tuning"],
    "trl": ["huggingface", "rlhf"],
    "wandb": ["experiment-tracking"],
    "mlflow": ["experiment-tracking"],
    "ray": ["distributed", "hyperparameter-tuning"],
    "optuna": ["hyperparameter-tuning"],
}

# Patterns that hint at what a code cell is *doing*
CELL_PURPOSE_PATTERNS: list[tuple[str, str]] = [
    (r"\bpd\.read_", "data-loading"),
    (r"\bopen\(.+\.(csv|json|parquet|xlsx)", "data-loading"),
    (r"\bDataLoader\b", "data-loading"),
    (r"\.fit\(", "model-training"),
    (r"\.train\(", "model-training"),
    (r"Trainer\(", "model-training"),
    (r"\.compile\(", "model-compilation"),
    (r"\.predict\(", "inference"),
    (r"\.evaluate\(", "evaluation"),
    (r"accuracy|precision|recall|f1.score|confusion.matrix", "evaluation"),
    (r"\.plot\(|\.show\(|plt\.", "visualization"),
    (r"sns\.", "visualization"),
    (r"\.head\(\)|\.describe\(\)|\.info\(\)|\.shape", "eda"),
    (r"\.fillna\(|\.dropna\(|\.replace\(|\.astype\(", "preprocessing"),
    (r"LabelEncoder|OneHotEncoder|StandardScaler|MinMaxScaler", "preprocessing"),
    (r"train_test_split", "data-splitting"),
    (r"pip install|!pip|!apt|!conda", "setup"),
    (r"from google\.colab import", "colab-specific"),
    (r"drive\.mount", "drive-mount"),
    (r"\.to_csv\(|\.to_json\(|\.save\(|torch\.save", "saving"),
    (r"\.load_state_dict\(|\.load\(", "model-loading"),
    (r"class\s+\w+\(nn\.Module\)", "model-definition"),
    (r"Sequential\(|Model\(", "model-definition"),
    (r"requests\.get|requests\.post|urllib", "api-call"),
    (r"BeautifulSoup|scrapy", "web-scraping"),
    (r"def\s+\w+", "function-definition"),
    (r"class\s+\w+", "class-definition"),
]


@dataclass
class CellInfo:
    """Rich analysis of a single cell."""

    cell_index: int
    imports: list[str] = field(default_factory=list)
    from_imports: dict[str, list[str]] = field(default_factory=dict)
    defined_names: list[str] = field(default_factory=list)
    used_names: list[str] = field(default_factory=list)
    function_defs: list[str] = field(default_factory=list)
    class_defs: list[str] = field(default_factory=list)
    purposes: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    complexity_score: float = 0.0  # 0-1 rough measure

    @property
    def top_level_libs(self) -> set[str]:
        libs = set()
        for imp in self.imports:
            libs.add(imp.split(".")[0])
        for imp in self.from_imports:
            libs.add(imp.split(".")[0])
        return libs


@dataclass
class NotebookGraph:
    """Dependency graph for a notebook's cells plus aggregated metadata."""

    notebook_id: str
    cell_infos: list[CellInfo] = field(default_factory=list)
    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    all_imports: set[str] = field(default_factory=set)
    all_domains: set[str] = field(default_factory=set)
    all_purposes: set[str] = field(default_factory=set)

    def dependency_chain(self, cell_index: int) -> list[int]:
        """Return ordered list of cells that *cell_index* transitively depends on."""
        if cell_index not in self.graph:
            return [cell_index]
        ancestors = nx.ancestors(self.graph, cell_index)
        chain = sorted(ancestors) + [cell_index]
        return chain


class CellAnalyzer:
    """Statically analyse notebook cells to build CellInfo and a dependency graph."""

    def analyze(self, notebook: ParsedNotebook) -> NotebookGraph:
        ng = NotebookGraph(notebook_id=notebook.notebook_id)

        for cell in notebook.cells:
            if cell.cell_type == "code" and not cell.is_empty:
                info = self._analyze_code_cell(cell)
            else:
                info = CellInfo(cell_index=cell.cell_index)
            ng.cell_infos.append(info)

        self._build_graph(ng, notebook)
        self._aggregate(ng)
        return ng

    # ------------------------------------------------------------------
    # Single-cell analysis
    # ------------------------------------------------------------------
    def _analyze_code_cell(self, cell: CellRecord) -> CellInfo:
        info = CellInfo(cell_index=cell.cell_index)

        cleaned = self._clean_source(cell.source)

        try:
            tree = ast.parse(cleaned)
        except SyntaxError:
            info.purposes = self._detect_purposes(cell.source)
            info.domains = self._detect_domains(cell.source)
            return info

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    info.imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = [a.name for a in node.names]
                info.from_imports[module] = names
                info.imports.append(module)
            elif isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                info.function_defs.append(node.name)
                info.defined_names.append(node.name)
            elif isinstance(node, ast.ClassDef):
                info.class_defs.append(node.name)
                info.defined_names.append(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    info.defined_names.extend(self._extract_names(target))
            elif isinstance(node, ast.AugAssign):
                info.defined_names.extend(self._extract_names(node.target))
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                info.used_names.append(node.id)

        info.defined_names = list(dict.fromkeys(info.defined_names))
        info.used_names = list(dict.fromkeys(info.used_names))

        info.purposes = self._detect_purposes(cell.source)
        info.domains = self._detect_domains(cell.source)
        info.complexity_score = self._score_complexity(tree, cell.source)

        return info

    # ------------------------------------------------------------------
    # Dependency graph construction
    # ------------------------------------------------------------------
    def _build_graph(self, ng: NotebookGraph, notebook: ParsedNotebook):
        """
        Build a DAG where edge (A → B) means cell B uses a name defined in cell A.
        Only considers code cells.
        """
        for info in ng.cell_infos:
            ng.graph.add_node(info.cell_index)

        defined_by: dict[str, int] = {}
        for info in ng.cell_infos:
            used = set(info.used_names)
            for name in used:
                if name in defined_by:
                    src = defined_by[name]
                    if src != info.cell_index:
                        ng.graph.add_edge(src, info.cell_index, variable=name)
            for name in info.defined_names:
                defined_by[name] = info.cell_index

    def _aggregate(self, ng: NotebookGraph):
        for info in ng.cell_infos:
            ng.all_imports.update(info.top_level_libs)
            ng.all_domains.update(info.domains)
            ng.all_purposes.update(info.purposes)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_source(source: str) -> str:
        """Strip magic commands and shell lines so AST can parse."""
        lines = []
        for line in source.split("\n"):
            stripped = line.lstrip()
            if stripped.startswith(("!", "%", "?")):
                lines.append("pass  # magic")
            else:
                lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _extract_names(node: ast.AST) -> list[str]:
        if isinstance(node, ast.Name):
            return [node.id]
        elif isinstance(node, ast.Tuple) or isinstance(node, ast.List):
            names = []
            for elt in node.elts:
                if isinstance(elt, ast.Name):
                    names.append(elt.id)
            return names
        elif isinstance(node, ast.Starred) and isinstance(node.value, ast.Name):
            return [node.value.id]
        return []

    @staticmethod
    def _detect_purposes(source: str) -> list[str]:
        found = set()
        for pattern, purpose in CELL_PURPOSE_PATTERNS:
            if re.search(pattern, source, re.IGNORECASE):
                found.add(purpose)
        return sorted(found)

    @staticmethod
    def _detect_domains(source: str) -> list[str]:
        found = set()
        lower = source.lower()
        for lib, domains in LIBRARY_DOMAINS.items():
            if lib.lower() in lower:
                found.update(domains)
        return sorted(found)

    @staticmethod
    def _score_complexity(tree: ast.AST, source: str) -> float:
        nodes = sum(1 for _ in ast.walk(tree))
        lines = source.count("\n") + 1
        raw = min(nodes / 200, 1.0) * 0.6 + min(lines / 80, 1.0) * 0.4
        return round(raw, 3)
