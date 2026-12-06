"""Tests for the embedding stage and simple search, using a fake model
(no downloads, runs in well under a second)."""

import hashlib
import json

import numpy as np
import pytest

from cei.embed.base import Embedder
from cei.embed.models import MODELS, get_embedder
from cei.embed.run import embed_repo, find_repo_dirs
from cei.embed.storage import EmbeddingSet, embeddings_dir
from cei.retrieve.simple import SimpleIndex, search


class FakeEmbedder(Embedder):
    """Bag-of-words vectors: texts sharing words get similar vectors."""

    key = "fake"
    model_id = "fake/bag-of-words"
    dimensions = 64

    def __init__(self):
        self.documents_embedded = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimensions, dtype=np.float32)
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_documents(self, texts):
        self.documents_embedded += len(texts)
        return np.stack([self._vec(t) for t in texts])

    def embed_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])


def write_chunks(repo_dir, texts):
    repo_dir.mkdir(parents=True, exist_ok=True)
    with open(repo_dir / "chunks.jsonl", "w") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"o/r:f{i}.py:1-2:0", "text": t,
                                "metadata": {"repo": "o/r", "path": f"f{i}.py",
                                             "start_line": 1, "end_line": 2, "symbol": None}}) + "\n")


TEXTS = ["parse github url owner repo", "split markdown by heading", "compute sha256 hash of text"]


def test_embed_repo_writes_aligned_files(tmp_path):
    repo = tmp_path / "o__r"
    write_chunks(repo, TEXTS)
    result = embed_repo(repo, FakeEmbedder())

    emb = EmbeddingSet.load(embeddings_dir(repo, "fake"))
    assert result["embedded"] == 3 and len(emb) == 3
    assert emb.vectors.shape == (3, 64) and emb.vectors.dtype == np.float32
    assert emb.ids == [f"o/r:f{i}.py:1-2:0" for i in range(3)]
    assert np.allclose(np.linalg.norm(emb.vectors, axis=1), 1.0)
    assert emb.info["model_id"] == "fake/bag-of-words"


def test_rerun_only_embeds_changed_chunks(tmp_path):
    repo = tmp_path / "o__r"
    write_chunks(repo, TEXTS)
    embed_repo(repo, FakeEmbedder())

    write_chunks(repo, TEXTS[:2] + ["a brand new chunk"])
    embedder = FakeEmbedder()
    result = embed_repo(repo, embedder)
    assert (result["embedded"], result["reused"]) == (1, 2)
    assert embedder.documents_embedded == 1

    result = embed_repo(repo, FakeEmbedder(), force=True)
    assert result["embedded"] == 3


def test_changed_model_settings_trigger_full_reembed(tmp_path):
    repo = tmp_path / "o__r"
    write_chunks(repo, TEXTS)
    embed_repo(repo, FakeEmbedder())

    class OtherSettings(FakeEmbedder):
        def fingerprint(self):
            return {**super().fingerprint(), "max_tokens": 1}

    assert embed_repo(repo, OtherSettings())["embedded"] == 3


def test_find_repo_dirs(tmp_path):
    write_chunks(tmp_path / "a__x", TEXTS)
    write_chunks(tmp_path / "b__y", TEXTS)
    assert [p.name for p in find_repo_dirs(tmp_path)] == ["a__x", "b__y"]
    assert find_repo_dirs(tmp_path / "a__x") == [tmp_path / "a__x"]


def test_search_ranks_matching_chunk_first(tmp_path):
    write_chunks(tmp_path / "o__r", TEXTS)
    embedder = FakeEmbedder()
    embed_repo(tmp_path / "o__r", embedder)

    index = SimpleIndex.load(tmp_path, "fake")
    hits = search("markdown heading", embedder, index, k=2)
    assert hits[0].chunk["metadata"]["path"] == "f1.py"
    assert hits[0].score >= hits[1].score

    assert SimpleIndex.load(tmp_path, "fake", repo="someone/else").chunks == []


def test_model_registry():
    assert set(MODELS) == {"gte-modernbert", "bge-m3", "qwen3-0.6b"}
    for spec in MODELS.values():
        assert spec.license in {"Apache-2.0", "MIT"}
    with pytest.raises(ValueError):
        get_embedder("not-a-model")
