"""cei-codemap: map one flow through a repository's code.

    cei-codemap -d rag_data --repo owner/name                       # main entry point
    cei-codemap -d rag_data --repo owner/name "how is an attack scored?"
    cei-codemap -d rag_data --repo owner/name --from Orchestrator.run --llm qwen2.5-coder:7b

Writes <repo folder>/codemaps/<start>.md (with a Mermaid diagram, which
GitHub renders) and <start>.html (diagram and steps, opens in any browser),
and prints the steps. With --llm each step gets a sentence from the model;
without it, the docstrings are used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cei.codemap.build import build_codemap, codemap_query, load_sources, save, to_text
from cei.embed.run import find_repo_dirs
from cei.graph.build import GRAPH_VERSION, CodeGraph


def repo_graph(repo_dir: Path) -> CodeGraph:
    """The repository's code graph, rebuilt if it is missing or older than this code."""
    graph = CodeGraph.load(repo_dir)
    if graph is None or graph.data.get("version") != GRAPH_VERSION:
        from cei.summarize.run import analyze_repo
        analyze_repo(repo_dir)
        graph = CodeGraph.load(repo_dir)
    if graph is None:
        raise SystemExit(f"No code graph for {repo_dir}: run cei-analyze first.")
    return graph


def pick_repo_dir(target: Path, repo: str | None) -> Path:
    dirs = find_repo_dirs(target)
    if repo:
        dirs = [d for d in dirs if d.name == repo.replace("/", "__")]
    if len(dirs) != 1:
        names = ", ".join(d.name.replace("__", "/") for d in find_repo_dirs(target)) or "none"
        raise SystemExit(f"Pick one repository with --repo (ingested: {names}).")
    return dirs[0]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Map one flow through a repository's code.")
    ap.add_argument("request", nargs="*", help='What to map, e.g. "how is an attack scored" (default: the main entry point)')
    ap.add_argument("-d", "--data", default="rag_data", help="Folder with ingested repositories (default: rag_data)")
    ap.add_argument("--repo", help="owner/name, when several repositories are ingested")
    ap.add_argument("--from", dest="start", metavar="NAME",
                    help="Start at this function, class or file (e.g. Orchestrator.run, run_loop_v1.py)")
    ap.add_argument("--depth", type=int, default=4, help="How deep to follow calls (default: 4)")
    ap.add_argument("--steps", type=int, default=32, help="At most this many steps (default: 32)")
    ap.add_argument("--llm", metavar="MODEL", help="Explain each step with this Ollama model")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--ollama-host", default=None)
    ap.add_argument("--embed-model", default=None, help="Embedding model for finding the code a request is about")
    ap.add_argument("-o", "--out", type=Path, help="Folder for the .md and .html (default: <repo>/codemaps)")
    args = ap.parse_args(argv)

    repo_dir = pick_repo_dir(Path(args.data), args.repo)
    graph = repo_graph(repo_dir)
    request = " ".join(args.request)

    def hits():
        from cei.embed.models import DEFAULT_MODEL, get_embedder
        from cei.retrieve.routed import retrieve
        from cei.retrieve.simple import SimpleIndex
        embedder = get_embedder(args.embed_model or DEFAULT_MODEL)
        index = SimpleIndex.load(repo_dir, embedder.key)
        if not len(index.chunks):
            return []
        return retrieve(codemap_query(request), embedder, index, 8, route="specific")

    try:
        cm = build_codemap(graph, request, hits if request else None, args.start, args.depth, args.steps)
    except ValueError as e:
        raise SystemExit(str(e))

    if args.llm:
        from cei.codemap.explain import explain
        from cei.generate.ollama import OllamaLLM
        llm = OllamaLLM(args.llm, host=args.ollama_host, num_ctx=args.num_ctx)
        print(f"Explaining {len(cm.steps)} steps with {args.llm} ...", file=sys.stderr)
        explain(cm, load_sources(repo_dir), llm)

    md, page = save(cm, args.out or repo_dir / "codemaps")
    print(to_text(cm))
    print(f"\nSaved {md}\n  and {page}")


if __name__ == "__main__":
    main()
