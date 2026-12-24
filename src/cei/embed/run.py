"""cei-embed: embed the chunks written by cei-ingest.

Reads  rag_data/<owner>__<repo>/chunks.jsonl
Writes rag_data/<owner>__<repo>/embeddings/<model-key>/  (see storage.py)

Re-running is cheap: a chunk whose text is unchanged since the last run with
the same model keeps its stored vector; only new or changed chunks are embedded.

Usage:
  cei-embed --list-models
  cei-embed rag_data                       # every repo in the folder, default model
  cei-embed rag_data --model qwen3-0.6b
  cei-embed rag_data/psf__requests --model bge-m3 --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from cei.embed.base import Embedder
from cei.embed.models import DEFAULT_MODEL, MODELS, describe_models, get_embedder
from cei.embed.storage import EmbeddingSet, embeddings_dir


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def read_chunks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_repo_records(repo_dir: Path) -> list[dict]:
    """Everything that gets embedded for a repo: the code chunks from cei-ingest,
    plus the file/folder/repo summaries from cei-analyze if they exist."""
    records = read_chunks(repo_dir / "chunks.jsonl")
    summaries = repo_dir / "summaries.jsonl"
    if summaries.is_file():
        records += read_chunks(summaries)
    return records


def find_repo_dirs(target: Path) -> list[Path]:
    """Accept either one repo folder (has chunks.jsonl) or the folder holding many."""
    if (target / "chunks.jsonl").is_file():
        return [target]
    return sorted(p.parent for p in target.glob("*/chunks.jsonl"))


def embed_repo(repo_dir: Path, embedder: Embedder, force: bool = False,
               progress: Callable[[int, int], None] | None = None,
               progress_every: int = 32) -> dict:
    """Embed one repo's chunks, reusing stored vectors where the text is unchanged.

    If `progress` is given it is called as progress(done, total) while
    embedding, after every `progress_every` chunks.
    """
    chunks = read_repo_records(repo_dir)
    out_dir = embeddings_dir(repo_dir, embedder.key)

    # Vectors from a previous run can be reused only if the model settings match.
    cache: dict[str, np.ndarray] = {}
    if not force and (out_dir / "info.json").is_file():
        old = EmbeddingSet.load(out_dir)
        if old.info.get("fingerprint") == embedder.fingerprint():
            cache = {h: v for h, v in zip(old.text_hashes, old.vectors)}

    ids = [c["id"] for c in chunks]
    hashes = [text_hash(c["text"]) for c in chunks]
    todo = [i for i, h in enumerate(hashes) if h not in cache]

    start = time.time()
    # Embedded in slices only so progress can be reported; the model still
    # batches inside each slice.
    step = len(todo) if progress is None else max(1, progress_every)
    for s in range(0, len(todo), max(1, step)):
        part = todo[s:s + step]
        new_vectors = embedder.embed_documents([chunks[i]["text"] for i in part])
        for i, v in zip(part, new_vectors):
            cache[hashes[i]] = v
        if progress:
            progress(s + len(part), len(todo))

    vectors = (np.stack([cache[h] for h in hashes]) if hashes
               else np.zeros((0, embedder.dimensions), dtype=np.float32))
    EmbeddingSet(ids, hashes, vectors, info={
        "model_key": embedder.key,
        "model_id": embedder.model_id,
        "fingerprint": embedder.fingerprint(),
        "source": "chunks.jsonl",
    }).save(out_dir)

    return {"repo_dir": str(repo_dir), "chunks": len(chunks), "embedded": len(todo),
            "reused": len(chunks) - len(todo), "seconds": round(time.time() - start, 1),
            "output_dir": str(out_dir)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Embed chunks.jsonl files with a local model.")
    ap.add_argument("target", nargs="?", default="rag_data",
                    help="Output folder of cei-ingest, or one repo folder in it (default: rag_data)")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL, choices=list(MODELS),
                    help=f"Embedding model (default: {DEFAULT_MODEL}). See --list-models.")
    ap.add_argument("--device", default=None,
                    help="cpu, cuda or mps (default: pick the best available)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="Cut inputs longer than this many tokens (default: 4096)")
    ap.add_argument("--force", action="store_true", help="Re-embed everything, ignore stored vectors")
    ap.add_argument("--list-models", action="store_true", help="Show the available models and exit")
    args = ap.parse_args()

    if args.list_models:
        print(describe_models())
        return

    repo_dirs = find_repo_dirs(Path(args.target))
    if not repo_dirs:
        sys.exit(f"No chunks.jsonl found in {args.target}. Run cei-ingest first.")

    print(f"Loading {MODELS[args.model].model_id} ...")
    embedder = get_embedder(args.model, device=args.device, batch_size=args.batch_size,
                            max_tokens=args.max_tokens)

    for repo_dir in repo_dirs:
        print(f"\n==> {repo_dir.name}")
        r = embed_repo(repo_dir, embedder, force=args.force)
        print(f"    {r['chunks']} chunks: {r['embedded']} embedded, {r['reused']} reused "
              f"in {r['seconds']}s  ({r['output_dir']})")


if __name__ == "__main__":
    main()
