<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI"/>
  <img src="https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge" alt="ChromaDB"/>
</p>

# ColabLens

**Notebook Intelligence — Search, understand, and rediscover your Jupyter notebooks.**

ColabLens is a RAG-powered search and knowledge system that indexes your Jupyter and Google Colab notebooks, analyzes them at the AST level, and lets you search across your entire collection using natural language, code similarity, or structured filters.

Stop losing track of that one notebook where you fine-tuned a ResNet, or the pandas pipeline you wrote six months ago. ColabLens remembers everything.

---

## Features

### Intelligent Indexing
- Parse `.ipynb` files with full cell-level granularity
- AST analysis extracts imports, function/class definitions, variable usage, and cell purposes
- Dependency graphs (via NetworkX) track data flow between cells
- Automatic library-to-domain mapping (`torch` → deep-learning, `pandas` → data-analysis)

### Six Search Modes
| Mode | Description |
|------|-------------|
| **Semantic** | Natural-language queries matched against notebook content |
| **Code Similarity** | Paste a snippet and find similar implementations |
| **Generative** | Describe what you want → LLM generates code → finds matching notebooks |
| **Hybrid** | Semantic search with library, domain, and purpose filters |
| **Notebook DNA** | Find notebooks by their library + domain fingerprint |
| **Ask (Q&A)** | RAG-style question answering over your indexed collection |

### Auto-Annotation
LLM-powered annotations at three levels:
- **Notebook** — title, summary, tags, quality score, category
- **Section** — logical groupings of cells with generated headers
- **Cell** — concise annotations for important code cells

### Snippet Extraction
Select any cell and extract a minimal, runnable script that includes its full dependency chain — all the imports, variables, and setup it needs.

### Web UI & CLI
- **Web dashboard** with stats, charts, notebook browser, and all search modes
- **CLI** for scripting, automation, and quick lookups from the terminal

### Google Drive Integration
Connect your Google account to pull Colab notebooks directly from Drive.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure

Copy the example environment file and add your OpenAI API key:

```bash
cp .env.example .env
```

```
OPENAI_API_KEY=sk-...
GOOGLE_CREDENTIALS_PATH=credentials.json   # optional, for Drive sync
COLAB_LENS_DATA_DIR=./data
```

### 3. Index your notebooks

```bash
# Index from a local directory
python cli.py index ./my-notebooks

# Or pull from Google Drive
python cli.py index-drive
```

### 4. Search

```bash
# Semantic search
python cli.py search "data augmentation for image classification"

# Q&A over your notebooks
python cli.py ask "Which notebooks use PyTorch DataLoaders?"

# Launch the web UI
python cli.py ui
```

Then open [http://localhost:8000](http://localhost:8000).

---

## CLI Reference

```
python cli.py <command> [options]
```

| Command | Description |
|---------|-------------|
| `index <path>` | Index notebooks from a local directory (recursive) |
| `index-drive` | Download and index notebooks from Google Drive |
| `search <query>` | Semantic search across indexed notebooks |
| `code-search` | Code similarity search (reads code from stdin) |
| `gen-search <desc>` | Generative search — describe, generate, match |
| `annotate` | Auto-annotate all un-annotated notebooks |
| `stats` | Display index statistics |
| `ask <question>` | Ask a question over your notebook collection |
| `ui` | Start the web UI on port 8000 |

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   Web UI / CLI                   │
├────────────┬────────────┬───────────┬───────────┤
│  Ingestion │  Indexing  │  Search   │ Annotation│
│            │            │           │           │
│  parser    │  embedder  │  engine   │ annotator │
│  analyzer  │  store     │  extractor│           │
│  drive     │            │           │           │
├────────────┴────────────┴───────────┴───────────┤
│        ChromaDB (vectors)  +  SQLite (metadata)  │
└─────────────────────────────────────────────────┘
```

| Layer | Role |
|-------|------|
| **Ingestion** | Parses `.ipynb` files, runs AST analysis, builds dependency graphs |
| **Indexing** | Generates OpenAI embeddings (with disk cache), stores in ChromaDB + SQLite |
| **Search** | Queries vectors and metadata, ranks results, extracts runnable snippets |
| **Annotation** | LLM-generated summaries, tags, and quality scores |

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Python, FastAPI, Uvicorn |
| Vector store | ChromaDB |
| Metadata store | SQLite (via sqlite-utils) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI GPT-4o-mini / GPT-4o |
| Notebook parsing | nbformat, AST module |
| Graph analysis | NetworkX |
| CLI | argparse, Rich |
| Frontend | Vanilla JS, HTML5, CSS3 |

---

## Project Structure

```
colablens/
├── cli.py                  # CLI entry point
├── server.py               # FastAPI backend
├── requirements.txt        # Python dependencies
├── .env.example            # Environment template
├── templates/
│   └── index.html          # Single-page web UI
├── static/
│   ├── css/style.css
│   └── js/app.js
├── colab_lens/             # Core package
│   ├── config.py           # Configuration
│   ├── pipeline.py         # Orchestration
│   ├── ingestion/
│   │   ├── parser.py       # .ipynb parsing
│   │   ├── analyzer.py     # AST & dependency analysis
│   │   └── drive.py        # Google Drive connector
│   ├── indexing/
│   │   ├── embedder.py     # OpenAI embeddings + cache
│   │   └── store.py        # ChromaDB + SQLite storage
│   ├── search/
│   │   ├── engine.py       # Search engine
│   │   └── extractor.py    # Snippet extraction
│   └── annotation/
│       └── annotator.py    # LLM-based annotation
└── data/
    ├── notebooks/          # Indexed .ipynb files
    ├── index/embed_cache/  # Cached embeddings
    └── chroma/             # ChromaDB persistence
```

---

## License

MIT
