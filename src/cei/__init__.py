"""Codebase Evolution Intelligence (cei).

Pipeline stages, one subpackage each:

    ingest    repos -> files -> chunks (JSONL)            [implemented]
    embed     chunks -> vectors (local models)            [implemented]
    store     vector index (and later the code graph)     [planned]
    retrieve  question -> relevant chunks                 [basic]
    generate  question + chunks -> answer (local LLM)     [implemented]
    agents    LLM agents that use the stages above        [planned]

Stages talk to each other through files on disk (e.g. chunks.jsonl), so any
one of them can be rewritten or swapped without touching the others.
"""

__version__ = "0.1.0"
