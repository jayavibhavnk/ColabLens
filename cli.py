#!/usr/bin/env python3
"""
ColabLens CLI — command-line interface for indexing, searching, and annotating.

Usage:
    python cli.py index <path>           Index notebooks from a directory
    python cli.py index-drive            Download & index from Google Drive
    python cli.py search <query>         Semantic search
    python cli.py code-search            Code similarity search (reads from stdin)
    python cli.py gen-search <desc>      Generative search
    python cli.py annotate               Auto-annotate all un-annotated notebooks
    python cli.py stats                  Show index statistics
    python cli.py ask <question>         RAG Q&A over your notebooks
    python cli.py ui                     Launch the Streamlit web UI
"""

import sys
import argparse

from rich.console import Console
from rich.table import Table

console = Console()


def cmd_index(args):
    from colab_lens.pipeline import Pipeline
    pipe = Pipeline(api_key=args.api_key)
    pipe.index_directory(args.path, annotate=args.annotate)


def cmd_index_drive(args):
    from colab_lens.pipeline import Pipeline
    pipe = Pipeline(api_key=args.api_key)
    pipe.index_from_drive(
        credentials_path=args.credentials,
        max_notebooks=args.max,
        annotate=args.annotate,
    )


def cmd_search(args):
    from colab_lens.search.engine import SearchEngine
    engine = SearchEngine(api_key=args.api_key)
    results = engine.semantic_search(args.query, n_results=args.n)

    for r in results:
        score = f"{r.score * 100:.0f}%"
        table = Table(title=f"{r.notebook_title} | Cell {r.cell_index} | {score} match")
        table.add_column("Source", style="cyan")
        source = r.source
        if source.startswith("[CODE]") or source.startswith("[MARKDOWN]"):
            source = "\n".join(source.split("\n")[1:])
        if source.startswith("Purpose:"):
            source = "\n".join(source.split("\n")[1:])
        table.add_row(source.strip()[:500])
        console.print(table)
        if r.purposes:
            console.print(f"  Purposes: {', '.join(r.purposes)}", style="dim")
        if r.domains:
            console.print(f"  Domains: {', '.join(r.domains)}", style="dim")
        console.print()


def cmd_code_search(args):
    from colab_lens.search.engine import SearchEngine
    console.print("[dim]Paste your code snippet, then press Ctrl+D:[/]")
    code = sys.stdin.read()
    engine = SearchEngine(api_key=args.api_key)
    results = engine.code_search(code, n_results=args.n)

    for r in results:
        score = f"{r.score * 100:.0f}%"
        console.print(f"[bold]{r.notebook_title}[/] | Cell {r.cell_index} | {score}")
        source = r.source
        if source.startswith("[CODE]"):
            source = "\n".join(source.split("\n")[1:])
        if source.startswith("Purpose:"):
            source = "\n".join(source.split("\n")[1:])
        console.print(source.strip()[:400], style="cyan")
        console.print()


def cmd_gen_search(args):
    from colab_lens.search.engine import SearchEngine
    engine = SearchEngine(api_key=args.api_key)
    result = engine.generative_search(args.description, n_results=args.n)

    console.print("[bold]Generated Code:[/]")
    console.print(result.generated_code, style="cyan")
    console.print(f"\n[dim]{result.explanation}[/]")
    console.print(f"\n[bold]Your Similar Implementations ({len(result.matches)} found):[/]")

    for r in result.matches:
        score = f"{r.score * 100:.0f}%"
        console.print(f"\n[bold]{r.notebook_title}[/] | Cell {r.cell_index} | {score}")
        source = r.source
        if source.startswith("[CODE]"):
            source = "\n".join(source.split("\n")[1:])
        if source.startswith("Purpose:"):
            source = "\n".join(source.split("\n")[1:])
        console.print(source.strip()[:400], style="cyan")


def cmd_annotate(args):
    from colab_lens.pipeline import Pipeline
    pipe = Pipeline(api_key=args.api_key)
    pipe.annotate_all()


def cmd_stats(args):
    from colab_lens.pipeline import Pipeline
    pipe = Pipeline(api_key=args.api_key)
    stats = pipe.stats()
    table = Table(title="ColabLens Index Stats")
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="cyan")
    for k, v in stats.items():
        table.add_row(k.replace("_", " ").title(), str(v))
    console.print(table)


def cmd_ask(args):
    from colab_lens.search.engine import SearchEngine
    engine = SearchEngine(api_key=args.api_key)
    answer = engine.ask(args.question)
    console.print(answer)


def cmd_ui(args):
    import uvicorn
    port = args.port if hasattr(args, 'port') else 8000
    console.print(f"[bold]Starting ColabLens at[/] [cyan]http://127.0.0.1:{port}[/]")
    uvicorn.run("server:app", host="127.0.0.1", port=port, reload=True)


def main():
    parser = argparse.ArgumentParser(
        description="ColabLens — RAG-powered search for your Colab notebooks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--api-key", default=None, help="OpenAI API key (or set OPENAI_API_KEY env)")
    sub = parser.add_subparsers(dest="command")

    p_index = sub.add_parser("index", help="Index notebooks from a directory")
    p_index.add_argument("path", help="Path to directory with .ipynb files")
    p_index.add_argument("--annotate", action="store_true", help="Also auto-annotate")
    p_index.set_defaults(func=cmd_index)

    p_drive = sub.add_parser("index-drive", help="Download & index from Google Drive")
    p_drive.add_argument("--credentials", default="credentials.json")
    p_drive.add_argument("--max", type=int, default=500)
    p_drive.add_argument("--annotate", action="store_true")
    p_drive.set_defaults(func=cmd_index_drive)

    p_search = sub.add_parser("search", help="Semantic search")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-n", type=int, default=10, help="Number of results")
    p_search.set_defaults(func=cmd_search)

    p_code = sub.add_parser("code-search", help="Code similarity search (reads stdin)")
    p_code.add_argument("-n", type=int, default=10)
    p_code.set_defaults(func=cmd_code_search)

    p_gen = sub.add_parser("gen-search", help="Generative search")
    p_gen.add_argument("description", help="Describe what you want")
    p_gen.add_argument("-n", type=int, default=10)
    p_gen.set_defaults(func=cmd_gen_search)

    p_ann = sub.add_parser("annotate", help="Auto-annotate unannotated notebooks")
    p_ann.set_defaults(func=cmd_annotate)

    p_stats = sub.add_parser("stats", help="Show index statistics")
    p_stats.set_defaults(func=cmd_stats)

    p_ask = sub.add_parser("ask", help="RAG Q&A about your notebooks")
    p_ask.add_argument("question", help="Your question")
    p_ask.set_defaults(func=cmd_ask)

    p_ui = sub.add_parser("ui", help="Launch the web UI")
    p_ui.add_argument("--port", type=int, default=8000, help="Port number")
    p_ui.set_defaults(func=cmd_ui)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
