"""Save and load embeddings as plain files next to the chunks.

Layout, per repo and per model:

    rag_data/<owner>__<repo>/embeddings/<model-key>/
        vectors.npy   float32 array, shape (n_chunks, dimensions), L2-normalised
        ids.jsonl     one line per row of vectors.npy: {"id": ..., "text_sha256": ...}
        info.json     which model / settings produced the vectors, and when

Plain files keep this stage independent: the store stage (e.g. Chroma) can
load these later, and switching vector databases never means re-embedding.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class EmbeddingSet:
    ids: list[str]
    text_hashes: list[str]
    vectors: np.ndarray                      # (n, dimensions) float32
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ids)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors.astype(np.float32, copy=False))
        with open(folder / "ids.jsonl", "w", encoding="utf-8") as f:
            for i, h in zip(self.ids, self.text_hashes):
                f.write(json.dumps({"id": i, "text_sha256": h}) + "\n")
        info = {**self.info, "count": len(self),
                "dimensions": int(self.vectors.shape[1]) if len(self) else self.info.get("dimensions"),
                "normalized": True,
                "updated_at": datetime.now(timezone.utc).isoformat()}
        (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "EmbeddingSet":
        rows = [json.loads(line) for line in
                (folder / "ids.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        vectors = np.load(folder / "vectors.npy")
        if len(rows) != len(vectors):
            raise ValueError(f"{folder}: ids.jsonl has {len(rows)} rows but vectors.npy has {len(vectors)}")
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        return cls([r["id"] for r in rows], [r["text_sha256"] for r in rows], vectors, info)


def embeddings_dir(repo_dir: Path, model_key: str) -> Path:
    return repo_dir / "embeddings" / model_key
