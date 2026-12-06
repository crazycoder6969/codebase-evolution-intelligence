"""Ingestion: turn GitHub repositories into RAG-ready JSONL.

Current: github_to_rag.py (snapshot of the latest commit, chunked by
function/class, heading or line window).

Room to grow here:
  - git history (commits, diffs, authors, dates) for the temporal side
  - code structure (imports, calls, inheritance) for the graph side
  - chunkers for more languages (e.g. via tree-sitter)
"""
