"""The common interface every embedding model implements.

Anything that turns text into vectors (a local model, a hosted API, a fake
used in tests) subclasses `Embedder`. The rest of the pipeline only talks to
this interface, so models can be added or swapped without other changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Turns text into L2-normalised float32 vectors.

    Because vectors are normalised, cosine similarity is a plain dot product.
    Documents (chunks) and queries (questions) have separate methods because
    many models encode them differently (e.g. an instruction on the query).
    """

    #: Short registry key, e.g. "gte-modernbert". Used in output folder names.
    key: str
    #: Full model identifier, e.g. "Alibaba-NLP/gte-modernbert-base".
    model_id: str
    #: Length of each vector.
    dimensions: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed chunks. Returns an array of shape (len(texts), dimensions)."""

    @abstractmethod
    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed questions. Returns an array of shape (len(texts), dimensions)."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one question. Returns an array of shape (dimensions,)."""
        return self.embed_queries([text])[0]

    def fingerprint(self) -> dict:
        """Settings that change the vectors. If any differ from what was used
        for stored vectors, those vectors must be recomputed."""
        return {"key": self.key, "model_id": self.model_id, "dimensions": self.dimensions}
