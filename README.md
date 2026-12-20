# codebase-evolution-intelligence
A temporal code intelligence system that analyses Python repositories, Git history, code dependencies and software evolution using GraphRAG and AI agents.

> **Status:** early. A basic RAG works end to end: ingest, embed, search, and answer with a local LLM. The other stages are planned (see the roadmap).

## Layout

```
src/cei/
├── ingest/     repos -> files -> chunks (JSONL)          implemented
├── embed/      chunks -> vectors (local models)          implemented
├── store/      vector index, later the code graph        planned
├── retrieve/   question -> relevant chunks               basic (brute-force search)
├── generate/   question + chunks -> answer (local LLM)   implemented
├── web/        local dashboard: add repos + chat         implemented
├── chat/       chats with memory: text + notebook        implemented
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

## Quick start: the dashboard

The easiest way to try everything is the local web dashboard: paste a
GitHub link, wait for it to be processed, then chat with it.

1. Install [Ollama](https://ollama.com) and download an answer model once:
   ```bash
   ollama pull qwen2.5-coder:7b
   ```
2. Install the project with the embedding and web extras:
   ```bash
   pip install -e ".[embed,web]"
   ```
3. Start the dashboard and open http://localhost:8000
   ```bash
   cei-web
   ```

In the dashboard:
- **Add a repository:** paste a GitHub URL and click Add. A progress bar shows
  cloning, chunking and embedding (a few minutes on a CPU).
- **Repositories:** pick one repo to chat with, or all of them. Badges show
  which embedding models each repo has been embedded with.
- **Settings:** embedding model, answer model (any model you have pulled in
  Ollama) and how many chunks to retrieve.
- **Chat:** answers stream in; click a source under the answer to see the
  exact code it came from.

The server only listens on your own computer (`127.0.0.1`). Data goes in
`rag_data/` (change with `--data`). The command-line tools below do the same
steps without the dashboard.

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

## Ask questions (local LLM with Ollama)

Answers come from a free local model run by [Ollama](https://ollama.com),
so your code never leaves your machine. Install Ollama, then download a model once:

```bash
ollama pull qwen2.5-coder:7b
```

```bash
cei-ask "how do I set an expiry time on a signed token?"
cei-ask "where is the url parsed?" --llm qwen2.5-coder:3b -k 4 --repo psf/requests
cei-ask "..." --show-prompt     # see exactly what is sent to the model
```

`cei-ask` retrieves the top chunks, sends them to the model as numbered
sources with instructions to answer only from them, streams the answer, and
lists the sources (file and lines) at the end.

| `--llm` | Download | Notes |
|---|---|---|
| `qwen2.5-coder:7b` (default) | 4.7 GB | good balance; needs ~8 GB RAM |
| `qwen2.5-coder:3b` | 1.9 GB | faster, weaker |
| `qwen2.5-coder:1.5b` | 1.0 GB | fastest; fine for quick tests |
| `qwen2.5-coder:14b` | 9 GB | better answers if you have 16 GB+ RAM or a GPU |

Any other Ollama model name works too. On a CPU, an answer takes about
1-2 minutes; with a GPU or Apple Silicon, a few seconds. `--num-ctx` sets the
model's context window (default 8192 tokens); the amount of retrieved code
sent is sized to fit it. Small models sometimes skip the inline `[1]`
citations, so check the **Sources** list printed after each answer.

To use a different kind of LLM (e.g. a hosted API), subclass `LLM` in
`src/cei/generate/base.py`.

## Chat (remembers the conversation)

`cei-ask` answers each question on its own. A chat sends the recent
questions and answers along with each new question, so follow-ups like
"which file is that in?" work. Opening a chat on a repository that is not
ingested yet clones, chunks and embeds it first. Ending a chat saves its
transcript to `rag_data/chats/`.

In a terminal:

```bash
cei-chat            # then type: start chat <github url> ... end chat ... quit
```

In a Jupyter, Kaggle or Colab notebook, a chat window with **New chat** and
**End chat** buttons runs inside the cell output (nothing is exposed to the
internet; on Kaggle it uses the notebook's GPU):

```python
from cei.chat import RepoChat, chat_ui
chat = RepoChat("rag_data")            # models load once and are reused
chat_ui(chat, repo_url="https://github.com/psf/requests")
```

`chat_console(chat)` gives the same `start chat` / `end chat` commands in a
notebook cell if the window does not display. The window needs ipywidgets
(`pip install -e ".[notebook]"`; preinstalled on Kaggle and Colab).

## Tests

```bash
pytest
```

## Roadmap

1. **Basic RAG:** ~~embed chunks~~, ~~answer with a local LLM~~ (done); next: better retrieval (keyword search, reranking), an evaluation set, a vector database.
2. **Git history:** commits, diffs, authors and dates per file and function (the temporal part).
3. **Code graph:** imports, calls and inheritance in a graph store (the GraphRAG part).
4. **Agents:** an LLM that picks between vector search, graph queries and history lookups.
