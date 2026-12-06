"""Embedding: turn chunks.jsonl records into vectors.

    base.py     Embedder, the common interface every model implements
    models.py   local free models (gte-modernbert, bge-m3, qwen3-0.6b) + registry
    storage.py  save/load vectors as files next to the chunks
    run.py      the cei-embed command

Room to grow: hosted models (e.g. Voyage) as another Embedder subclass,
more local models as extra ModelSpec entries.
"""

from cei.embed.base import Embedder
from cei.embed.models import DEFAULT_MODEL, MODELS, get_embedder

__all__ = ["Embedder", "get_embedder", "MODELS", "DEFAULT_MODEL"]
