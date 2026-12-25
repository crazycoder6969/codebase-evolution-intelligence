"""cei-analyze: build the code graph and the file/folder/repo summaries.

Reads  rag_data/<owner>__<repo>/documents.jsonl   (from cei-ingest)
Writes rag_data/<owner>__<repo>/graph.json        (see cei.graph)
       rag_data/<owner>__<repo>/summaries.jsonl   (embedded by cei-embed with the chunks)

cei-ingest runs this automatically (without --llm), so it is only needed to
add LLM-written summaries, or to analyze repos ingested before it existed.
Then run cei-embed again: only new or changed summaries are embedded.

Usage:
  cei-analyze                          # every repo in rag_data, no LLM
  cei-analyze rag_data/psf__requests --llm qwen2.5-coder:7b
  cei-analyze rag_data/psf__requests --show repo      # print the repo summary
  cei-analyze rag_data/psf__requests --show diagram   # folder dependency diagram (Mermaid)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from cei.embed.run import find_repo_dirs, read_chunks
from cei.generate.base import LLM
from cei.graph.build import CodeGraph, write_graph
from cei.summarize.cards import build_cards, card_records
from cei.summarize.llm import SummaryCache, llm_summaries


def analyze_repo(repo_dir: Path, llm: LLM | None = None,
                 progress: Callable[[str], None] | None = None) -> dict:
    documents = read_chunks(repo_dir / "documents.jsonl")
    graph = CodeGraph(write_graph(repo_dir, documents))
    stats_path = repo_dir / "repo_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else None

    cache = SummaryCache(repo_dir / "summary_cache.json")
    summaries, file_notes, folder_notes = llm_summaries(documents, graph, cache, llm, progress=progress,
                                                         stats=stats)
    model = llm.name if llm else cache.model
    cache.save(model)

    cards = build_cards(documents, graph, file_notes, folder_notes, stats)
    records = card_records(cards, documents, summaries, model)
    with open(repo_dir / "summaries.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    edges = graph.data["edges"]
    return {"repo_dir": str(repo_dir), "files": sum(c.level == "file" for c in cards),
            "folders": sum(c.level == "folder" for c in cards),
            "graph_nodes": len(graph.nodes),
            "imports": sum(e["kind"] == "imports" for e in edges),
            "calls": sum(e["kind"] == "calls" for e in edges),
            "llm_summaries": len(summaries), "new_llm_calls": cache.new_calls}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the code graph and file/folder/repo summaries.")
    ap.add_argument("target", nargs="?", default="rag_data",
                    help="Output folder of cei-ingest, or one repo folder in it (default: rag_data)")
    ap.add_argument("--llm", metavar="MODEL",
                    help="Also write summaries with this Ollama model, e.g. qwen2.5-coder:7b (slow)")
    ap.add_argument("--num-ctx", type=int, default=8192, help="LLM context window (default: 8192)")
    ap.add_argument("--ollama-host", default=None, help="Default: $OLLAMA_HOST or localhost:11434")
    ap.add_argument("--show", choices=["repo", "diagram"],
                    help="Print the repo summary or the folder dependency diagram afterwards")
    args = ap.parse_args()

    repo_dirs = [d for d in find_repo_dirs(Path(args.target)) if (d / "documents.jsonl").is_file()]
    if not repo_dirs:
        sys.exit(f"No ingested repos in {args.target}. Run cei-ingest first.")

    llm = None
    if args.llm:
        from cei.generate.ollama import OllamaLLM
        llm = OllamaLLM(args.llm, host=args.ollama_host, num_ctx=args.num_ctx)

    for repo_dir in repo_dirs:
        print(f"==> {repo_dir.name}")
        stats = analyze_repo(repo_dir, llm, progress=lambda m: print(f"    {m}", flush=True))
        print(f"    {stats['files']} files, {stats['folders']} folders, {stats['graph_nodes']} graph nodes, "
              f"{stats['imports']} imports, {stats['calls']} calls, "
              f"{stats['llm_summaries']} LLM summaries ({stats['new_llm_calls']} new)")
        if args.show == "repo":
            records = read_chunks(repo_dir / "summaries.jsonl")
            print("\n" + next(r["text"] for r in records if r["metadata"]["level"] == "repo") + "\n")
        elif args.show == "diagram":
            print("\n" + CodeGraph.load(repo_dir).mermaid_folders() + "\n")
    print("\nNext: cei-embed (embeds the new summaries; unchanged chunks are reused)")


if __name__ == "__main__":
    main()
