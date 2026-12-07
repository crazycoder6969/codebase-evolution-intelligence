"""Local, free embedding models (run on your own machine via sentence-transformers).

All models here are permissively licensed (Apache 2.0 / MIT, commercial use
allowed) and need no `trust_remote_code`, so no Python code is downloaded and
run from the model's page. Weights are downloaded from Hugging Face on first
use and cached (by default in ~/.cache/huggingface).

To add a model: append a `ModelSpec` to `MODELS`. Nothing else needs to change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from cei.embed.base import Embedder


@dataclass(frozen=True)
class ModelSpec:
    key: str                  # short name used on the command line
    model_id: str             # Hugging Face model id
    dimensions: int
    max_tokens: int           # the model's own input limit
    size: str
    license: str
    summary: str
    query_prompt: str = ""    # text put in front of every question
    document_prompt: str = "" # text put in front of every chunk


MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec(
            key="gte-modernbert",
            model_id="Alibaba-NLP/gte-modernbert-base",
            dimensions=768,
            max_tokens=8192,
            size="149M params",
            license="Apache-2.0",
            summary="Small and fast; strong on the CoIR code-retrieval benchmark. Good default on a laptop.",
        ),
        ModelSpec(
            key="bge-m3",
            model_id="BAAI/bge-m3",
            dimensions=1024,
            max_tokens=8192,
            size="568M params",
            license="MIT",
            summary="Widely used general model; multilingual, so handles non-English comments and docs.",
        ),
        ModelSpec(
            key="qwen3-0.6b",
            model_id="Qwen/Qwen3-Embedding-0.6B",
            dimensions=1024,
            max_tokens=32768,
            size="600M params",
            license="Apache-2.0",
            summary="Highest quality of the three; slowest on CPU. Uses an instruction on questions.",
            # Qwen3-Embedding expects "Instruct: <task>\nQuery:<question>" on queries only.
            query_prompt=(
                "Instruct: Given a question about a code repository, retrieve the code "
                "or documentation that answers it\nQuery:"
            ),
        ),
    ]
}

DEFAULT_MODEL = "gte-modernbert"


class SentenceTransformerEmbedder(Embedder):
    """Runs any `ModelSpec` locally with the sentence-transformers library."""

    def __init__(self, spec: ModelSpec, device: str | None = None,
                 batch_size: int = 16, max_tokens: int = 4096):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # keep `cei-embed --help` usable without the extra installed
            raise ImportError(
                "Local embedding models need the 'embed' extra: pip install -e \".[embed]\""
            ) from e

        self.spec = spec
        self.key = spec.key
        self.model_id = spec.model_id
        self.dimensions = spec.dimensions
        self.batch_size = batch_size
        # Inputs longer than this many tokens are cut off. Chunks are capped at
        # ~6000 characters (~2000 tokens), so 4096 leaves headroom while
        # keeping memory use reasonable.
        self.max_tokens = min(max_tokens, spec.max_tokens)

        # Hide the per-load "Loading weights" progress bar and info logs.
        # (A notice that float16 may be slow on CPU can still appear; on a
        # 4-core CPU float16 measured ~2x faster than float32, so it is left.)
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()

        # device=None lets sentence-transformers pick CUDA / Apple MPS / CPU.
        self._model = SentenceTransformer(spec.model_id, device=device)
        self._model.max_seq_length = self.max_tokens

    def _encode(self, texts: list[str], prompt: str, show_progress: bool) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            prompt=prompt or None,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return vectors.astype(np.float32, copy=False)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.spec.document_prompt, show_progress=len(texts) > self.batch_size)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.spec.query_prompt, show_progress=False)

    def fingerprint(self) -> dict:
        return {**super().fingerprint(), "document_prompt": self.spec.document_prompt,
                "max_tokens": self.max_tokens}


def get_embedder(key: str = DEFAULT_MODEL, **kwargs) -> Embedder:
    """Build an embedder by registry key, e.g. get_embedder("bge-m3", device="cpu")."""
    if key not in MODELS:
        raise ValueError(f"Unknown model {key!r}. Choose from: {', '.join(MODELS)}")
    return SentenceTransformerEmbedder(MODELS[key], **kwargs)


def describe_models() -> str:
    lines = []
    for spec in MODELS.values():
        d = asdict(spec)
        default = "  (default)" if spec.key == DEFAULT_MODEL else ""
        lines.append(
            f"{d['key']}{default}\n"
            f"    {d['model_id']}  |  {d['size']}  |  {d['dimensions']} dims  |  "
            f"{d['max_tokens']} tokens  |  {d['license']}\n"
            f"    {d['summary']}"
        )
    return "\n".join(lines)
