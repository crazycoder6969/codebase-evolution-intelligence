"""cei-ask: answer a question about the ingested code with a local LLM.

Pipeline: question -> embed -> retrieve -> prompt -> LLM -> answer with
numbered citations, followed by the list of sources (with GitHub links).

Retrieval is routed (see cei.retrieve.routed): broad questions about the
whole repo get the repo/folder/file summaries and docs; specific questions
get code chunks plus their graph neighbours. --no-routing turns that off.

Needs: chunks from cei-ingest, vectors from cei-embed, and Ollama running
with the chosen model pulled (`ollama pull qwen2.5-coder:7b`).

Usage:
  cei-ask "how do I set an expiry time on a signed token?"
  cei-ask "where is the url parsed?" --llm qwen2.5-coder:3b -k 4
  cei-ask "..." --model qwen3-0.6b --repo psf/requests --show-prompt
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from cei.embed.base import Embedder
from cei.embed.models import DEFAULT_MODEL as DEFAULT_EMBED_MODEL, MODELS, get_embedder
from cei.generate.base import LLM, TokenHandler
from cei.generate.ollama import DEFAULT_MODEL as DEFAULT_LLM, OllamaError, OllamaLLM
from cei.generate.prompt import build_messages, context_budget, source_label
from cei.generate.prompt import source_url
from cei.retrieve.routed import classify, retrieve
from cei.retrieve.simple import Hit, SimpleIndex


@dataclass
class Answer:
    text: str
    sources: list[Hit]   # in citation order: sources[0] is [1]
    html: str = ""       # a richer rendering for the notebook (codemaps), if any
    files: list = field(default_factory=list)   # files written for this answer (codemaps)


def answer_question(question: str, embedder: Embedder, index: SimpleIndex, llm: LLM,
                    k: int = 6, max_context_chars: int = 18000,
                    on_token: TokenHandler | None = None, routed: bool = True) -> Answer:
    hits = retrieve(question, embedder, index, k, routed=routed)
    if not hits:
        return Answer("No indexed code to search. Run cei-ingest and cei-embed first.", [])
    messages, used = build_messages(question, hits, max_context_chars)
    return Answer(llm.chat(messages, on_token=on_token), used)


def main() -> None:
    ap = argparse.ArgumentParser(description="Answer a question about ingested code with a local LLM (Ollama).")
    ap.add_argument("question")
    ap.add_argument("-d", "--data", default="rag_data", help="cei-ingest output folder (default: rag_data)")
    ap.add_argument("-m", "--model", default=DEFAULT_EMBED_MODEL, choices=list(MODELS),
                    help="Embedding model the chunks were embedded with")
    ap.add_argument("--llm", default=DEFAULT_LLM, help=f"Ollama model (default: {DEFAULT_LLM})")
    ap.add_argument("-k", "--top-k", type=int, default=6, help="Chunks to retrieve (default: 6)")
    ap.add_argument("--num-ctx", type=int, default=8192,
                    help="LLM context window in tokens (default: 8192)")
    ap.add_argument("--repo", help="Only use this repo, e.g. psf/requests")
    ap.add_argument("--ollama-host", default=None, help="Default: $OLLAMA_HOST or localhost:11434")
    ap.add_argument("--device", default=None, help="Device for the embedding model")
    ap.add_argument("--show-prompt", action="store_true", help="Print the full prompt sent to the LLM")
    ap.add_argument("--no-routing", action="store_true",
                    help="Plain top-k similarity search instead of routing broad and specific questions")
    args = ap.parse_args()

    index = SimpleIndex.load(Path(args.data), args.model, args.repo)
    if not index.chunks:
        sys.exit(f"No embeddings for model {args.model!r} in {args.data}. "
                 f"Run: cei-embed {args.data} --model {args.model}")

    embedder = get_embedder(args.model, device=args.device)
    llm = OllamaLLM(args.llm, host=args.ollama_host, num_ctx=args.num_ctx)
    budget = context_budget(args.num_ctx)

    if args.show_prompt:
        hits = retrieve(args.question, embedder, index, args.top_k, routed=not args.no_routing)
        print(f"(question type: {classify(args.question)})")
        messages, _ = build_messages(args.question, hits, budget)
        for m in messages:
            print(f"----- {m['role']} -----\n{m['content']}\n")
        print("----- answer -----")

    try:
        result = answer_question(args.question, embedder, index, llm, k=args.top_k,
                                 max_context_chars=budget, routed=not args.no_routing,
                                 on_token=lambda t: print(t, end="", flush=True))
    except OllamaError as e:
        sys.exit(f"\n{e}")

    print("\n\nSources:")
    for i, hit in enumerate(result.sources, 1):
        note = f", {hit.note}" if hit.note else ""
        print(f"  [{i}] {source_label(hit)}  (score {hit.score:.3f}{note})")
        url = source_url(hit)
        if url:
            print(f"      {url}")


if __name__ == "__main__":
    main()
