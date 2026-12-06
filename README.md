# codebase-evolution-intelligence
A temporal code intelligence system that analyses Python repositories, Git history, code dependencies and software evolution using GraphRAG and AI agents.

> **Status:** early. Ingestion works; the other stages are planned (see the roadmap).

## Layout

```
src/cei/
├── ingest/     repos -> files -> chunks (JSONL)          implemented
├── embed/      chunks -> vectors                         planned
├── store/      vector index, later the code graph        planned
├── retrieve/   question -> relevant chunks               planned
└── agents/     LLM agents using the stages above         planned
tests/          offline tests (no network needed)
```

Each stage is its own subpackage. Stages hand data to each other as files
on disk (for example `chunks.jsonl`), so any one of them can be rewritten
or replaced without touching the others.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.10+ and `git` on your PATH.

## Ingest repositories

```bash
cei-ingest https://github.com/psf/requests -o rag_data
```

For each repo this writes `rag_data/<owner>__<repo>/` with:

| File | Contents |
|---|---|
| `chunks.jsonl` | one record per chunk (`id`, `text`, `metadata`): the input for embedding |
| `documents.jsonl` | one record per file, full text |
| `repo_overview.md` | languages, file tree, README excerpt |

plus `rag_data/manifest.json` summarising the run. Python files are chunked
by top-level function/class, Markdown by heading, everything else by
overlapping line windows. Set `GITHUB_TOKEN` to ingest private repos.
Run `cei-ingest --help` for all options. `rag_data/` is git-ignored.

## Tests

```bash
pytest
```

## Roadmap

1. **Basic RAG:** embed chunks, store them in a vector database, retrieve, and answer with an LLM.
2. **Git history:** commits, diffs, authors and dates per file and function (the temporal part).
3. **Code graph:** imports, calls and inheritance in a graph store (the GraphRAG part).
4. **Agents:** an LLM that picks between vector search, graph queries and history lookups.
