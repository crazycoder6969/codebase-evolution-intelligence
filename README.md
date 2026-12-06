# codebase-evolution-intelligence
A temporal code intelligence system that analyses Python repositories, Git history, code dependencies and software evolution using GraphRAG and AI agents.

> **Status:** early. Ingestion, embedding and a simple search work; the other stages are planned (see the roadmap).

## Layout

```
src/cei/
├── ingest/     repos -> files -> chunks (JSONL)          implemented
├── embed/      chunks -> vectors (local models)          implemented
├── store/      vector index, later the code graph        planned
├── retrieve/   question -> relevant chunks               basic (brute-force search)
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

## Embed the chunks

Three free local models are built in (all Apache 2.0 / MIT, run on your machine):

| `--model` | Model | Size | Notes |
|---|---|---|---|
| `gte-modernbert` (default) | Alibaba-NLP/gte-modernbert-base | 149M | fastest; strong on code retrieval |
| `bge-m3` | BAAI/bge-m3 | 568M | general, multilingual |
| `qwen3-0.6b` | Qwen/Qwen3-Embedding-0.6B | 600M | highest quality, slowest on CPU |

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: small CPU-only PyTorch
pip install -e ".[embed]"
cei-embed rag_data                      # default model, every repo in rag_data
cei-embed rag_data --model qwen3-0.6b   # or pick a model
cei-embed --list-models
```

The first run downloads the model (0.3 to 1.2 GB) from Hugging Face. Vectors
are written next to the chunks, in
`rag_data/<owner>__<repo>/embeddings/<model>/` (`vectors.npy`, `ids.jsonl`,
`info.json`). Re-running only embeds new or changed chunks. On a CPU, expect
roughly one to a few seconds per chunk depending on the model; a GPU (`--device cuda`)
or Apple Silicon (`--device mps`) is much faster.

To add a model, add a `ModelSpec` to `src/cei/embed/models.py`. To add a
different kind of model (e.g. a hosted API), subclass `Embedder` in
`src/cei/embed/base.py`.

## Search

```bash
cei-search "where is the github url parsed?"
cei-search "how are markdown files split?" --model qwen3-0.6b -k 3 --repo psf/requests
```

Use the same `--model` the chunks were embedded with.

## Tests

```bash
pytest
```

## Roadmap

1. **Basic RAG:** ~~embed chunks~~ (done), store them in a vector database, better retrieval (keyword search, reranking), and answer with an LLM.
2. **Git history:** commits, diffs, authors and dates per file and function (the temporal part).
3. **Code graph:** imports, calls and inheritance in a graph store (the GraphRAG part).
4. **Agents:** an LLM that picks between vector search, graph queries and history lookups.
