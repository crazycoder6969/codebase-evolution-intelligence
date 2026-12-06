"""Retrieval: find the chunks relevant to a question.

Current: simple.py, brute-force semantic search over the stored vectors
(the cei-search command).

Room to grow: a vector store for large corpora, keyword search (BM25) for
exact names, metadata filters (repo, path, language, commit) and reranking.
"""
