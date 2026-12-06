"""Embedding: turn chunks.jsonl records into vectors.  [planned]

Intended shape: a small Embedder interface (embed_documents / embed_query)
with one implementation per provider (e.g. Voyage, a local open-weight
model), chosen by config, so models can be compared and swapped.
"""
