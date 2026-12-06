"""cei-search: a minimal semantic search over embedded chunks.

Brute force: compares the question's vector with every stored chunk vector
(a dot product, since vectors are normalised). Fast enough for tens of
thousands of chunks, and needs no database. Mainly a check that the
embeddings make sense; a vector store, keyword search and reranking can
replace or extend it later.

Usage:
  cei-search "where is the github url parsed?"
  cei-search "how are markdown files split?" --model qwen3-0.6b -k 3
  cei-search "retry logic" --repo psf/requests
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cei.embed.base import Embedder
from cei.embed.models import DEFAULT_MODEL, MODELS, get_embedder
from cei.embed.run import find_repo_dirs, read_chunks
from cei.embed.storage import EmbeddingSet, embeddings_dir


@dataclass
class Hit:
    score: float
    chunk: dict


class SimpleIndex:
    """All chunks and vectors for one model, held in memory."""

    def __init__(self, chunks: list[dict], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def load(cls, target: Path, model_key: str, repo: str | None = None) -> "SimpleIndex":
        chunks: list[dict] = []
        parts: list[np.ndarray] = []
        for repo_dir in find_repo_dirs(target):
            folder = embeddings_dir(repo_dir, model_key)
            if not (folder / "info.json").is_file():
                continue
            emb = EmbeddingSet.load(folder)
            by_id = {c["id"]: c for c in read_chunks(repo_dir / "chunks.jsonl")}
            keep = [i for i, cid in enumerate(emb.ids)
                    if cid in by_id and (repo is None or by_id[cid]["metadata"].get("repo") == repo)]
            chunks += [by_id[emb.ids[i]] for i in keep]
            parts.append(emb.vectors[keep])
        vectors = np.concatenate(parts) if parts else np.zeros((0, 1), dtype=np.float32)
        return cls(chunks, vectors)

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.vectors @ query_vector
        top = np.argsort(-scores)[:k]
        return [Hit(float(scores[i]), self.chunks[i]) for i in top]


def format_hit(rank: int, hit: Hit, preview_lines: int = 6) -> str:
    m = hit.chunk["metadata"]
    where = m["path"] if m.get("start_line") is None else f"{m['path']}:{m['start_line']}-{m['end_line']}"
    symbol = f"  [{m['symbol']}]" if m.get("symbol") else ""
    # Skip the "Repository/File/Section" header that ingestion adds to the text
    body = hit.chunk["text"].split("\n\n", 1)[-1]
    preview = "\n".join("      " + line for line in body.splitlines()[:preview_lines])
    return f"{rank}. {hit.score:.3f}  {m['repo']}  {where}{symbol}\n{preview}"


def search(question: str, embedder: Embedder, index: SimpleIndex, k: int = 5) -> list[Hit]:
    return index.search(embedder.embed_query(question), k)


def main() -> None:
    ap = argparse.ArgumentParser(description="Semantic search over embedded chunks.")
    ap.add_argument("question")
    ap.add_argument("-d", "--data", default="rag_data", help="cei-ingest output folder (default: rag_data)")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL, choices=list(MODELS),
                    help="Must be the model the chunks were embedded with")
    ap.add_argument("-k", "--top-k", type=int, default=5)
    ap.add_argument("--repo", help="Only search this repo, e.g. psf/requests")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    index = SimpleIndex.load(Path(args.data), args.model, args.repo)
    if not index.chunks:
        sys.exit(f"No embeddings for model {args.model!r} in {args.data}. "
                 f"Run: cei-embed {args.data} --model {args.model}")

    embedder = get_embedder(args.model, device=args.device)
    for rank, hit in enumerate(search(args.question, embedder, index, args.top_k), 1):
        print(format_hit(rank, hit) + "\n")


if __name__ == "__main__":
    main()
