# codebase-evolution-intelligence
A temporal code intelligence system that analyses Python repositories, Git history, code dependencies and software evolution using GraphRAG and AI agents.

> **Status:** early. A RAG works end to end: ingest, a code graph, file/folder/repo summaries, embed, routed search, and answers with a local LLM, in a chat that remembers the conversation. Git history is next (see the roadmap).

## Layout

```
src/cei/
├── ingest/     repos -> files -> chunks (JSONL)          implemented
├── embed/      chunks -> vectors (local models)          implemented
├── graph/      code graph from ast: imports, calls, ...   implemented
├── summarize/  file / folder / repo summaries            implemented
├── codemap/    one flow through the code, with a diagram  implemented
├── retrieve/   question -> relevant chunks (routed)      implemented
├── eval/       retrieval test questions + metrics        implemented
├── generate/   question + chunks -> answer (local LLM)   implemented
├── web/        local dashboard: add repos + chat         implemented
├── chat/       chats with memory: text + notebook        implemented
└── agents/     LLM agents using the stages above         planned
eval/           test question sets for cei-eval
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
| `repo_stats.json` | size of the checkout and of what was ingested |
| `graph.json` | code graph (see below) |
| `summaries.jsonl` | one summary per file, per folder and for the repo (embedded like chunks) |

plus `rag_data/manifest.json` summarising the run. Python files are chunked
by top-level function/class, Markdown by heading, everything else by
overlapping line windows (`--chunker omnichunk` uses the
[omnichunk](https://pypi.org/project/omnichunk/) library instead, after
`pip install -e ".[chunk]"`). Set `GITHUB_TOKEN` to ingest private repos.
Run `cei-ingest --help` for all options. `rag_data/` is git-ignored.

Files that may hold secrets (`.env`, `.env.*`, `*.pem`, `*.key`, `id_rsa`,
`.netrc`, `.npmrc`, `credentials.json`, ...) and generated files (lock
files, `*.min.js`, source maps) are never ingested. To limit what is read:

```bash
cei-ingest URL --include-dir src --include-dir docs   # only these folders (+ files at the root)
cei-ingest URL --exclude-dir tests --exclude-dir docs/old
```

A name without `/` matches a folder of that name anywhere; a path with `/`
matches that folder.

## Code graph and summaries

At the end of `cei-ingest`, each repo is analysed without any LLM:

- **Code graph** (`graph.json`, built with Python's `ast`): modules, classes
  and functions with their lines, signatures and docstrings; which modules
  import which (relative imports resolved), which classes inherit from
  which, and which functions call which, in order and with the line of each
  call; entry points (`if __name__ == "__main__"` and `[project.scripts]`)
  and the function each one starts. Calls are resolved through simple type
  tracking: `x = Foo()`, `self.foo = Foo()` in any method, `def f(x: Foo)`,
  `x = make()` where `make() -> Foo`, `super()`, and inherited methods. A
  value that can be one of several types (`Optional[A]`, `Union[A, B]`,
  `A | B`, a module-level alias such as `AnyTarget = Union[...]`,
  `A() if fast else B()`) gets a call edge to each type's method. Parameters
  without an annotation take the types of the arguments they are called
  with. Calls through dicts, queues, callbacks or objects chosen at run time
  are not seen.
- **Summary cards** (`summaries.jsonl`): one per file (purpose from its
  docstring or first heading, what it defines, what it uses, what uses it),
  one per folder (its files and what they are for, which folders it depends
  on), and one for the repository (description, README intro, layout, most
  used modules, entry points, documentation). They are embedded with the
  chunks, so questions about purpose and structure can find them.

Optionally, a local LLM writes a short summary on top of each card,
bottom-up (files, then folders, then the repo). Results are cached by input,
so re-running only summarises what changed. It is slow on a CPU (one model
call per code file) but fine on a GPU:

```bash
cei-analyze rag_data/psf__requests --llm qwen2.5-coder:7b
cei-embed rag_data                                   # embeds the new summaries
cei-analyze rag_data/psf__requests --show repo       # print the repo summary
cei-analyze rag_data/psf__requests --show diagram    # folder dependencies as Mermaid
```

Repos ingested before this existed: run `cei-analyze rag_data` then
`cei-embed rag_data` (or just open them in a chat, which does it).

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

Use the same `--model` the chunks were embedded with. `cei-search` is a
plain similarity search; `cei-ask`, the chat and the dashboard route
questions (below).

## Routing broad and specific questions

Questions about the repository as a whole ("what is this repo for?", "how
is it organised?", "where do I start?") get the repository summary first,
then folder and file summaries and documentation. Other questions get code
chunks first, then the rest of a class or function that was split across
chunks, its graph neighbours (what it calls or inherits from, and what calls
it) and the summary of its file. Each source is listed with a GitHub link to
the exact lines at the ingested commit. `cei-ask --no-routing` turns this off.

Also routed to the summaries: questions about size ("how many bytes?" — the
repo summary records the checkout size) and about what the project uses
("which models are used?" — summaries of config files list their keys and
values such as `model:`). In a chat, a short follow-up like "can you
estimate it?" keeps the previous question's route and is searched together
with it. Large JSON/JSONL/CSV files (results, datasets) are ranked lower
unless the question is about results or data, and text that appears in
several files (copies) is only used once.

### Questions about how parts connect (flow route)

Some questions need several pieces of code that are far apart and do not
share words with the question: "how does scoring work end to end?", "what
happens when an attack succeeds?", "which parts use the strategy library,
and why?". Search finds one piece; the code graph says where the others are.
These questions take the flow route:

- **forward** ("end to end", "step by step", "how does X work"): search for
  the topic, move up to the function in that file that drives it, then
  follow its calls in order (3 levels deep).
- **after** ("what happens when / after ..."): start where the event is
  handled and follow what it calls.
- **callers** ("which parts use X", "who calls X", "where is X queried"):
  every place that calls or creates X (for a class, its subclasses count
  too), with the line, and who calls those.

The model gets an outline of the flow first (each step with its file, lines,
call line and docstring), then the code of the call sites and of the
functions on the flow, in flow order, at most 2 chunks per function, then
the best plain matches as a safety net. If the graph gives no flow, the
question is answered the specific way.

## Measure retrieval

`cei-eval` checks, without an LLM, whether the files that answer a question
are retrieved. Question sets are JSONL files in `eval/`:

```bash
cei-eval eval/itsdangerous.jsonl              # needs pallets/itsdangerous ingested + embedded
cei-eval eval/itsdangerous.jsonl --details    # what was found for each question
```

It compares plain search over code (how CEI worked before summaries), plain
search over everything, routed search without the flow route (`noflow`) and
routed search. With `gte-modernbert`, top 6, broad and specific questions:

| Question set | Plain search over code | Routed |
|---|---|---|
| `itsdangerous.jsonl` (18) | 78% found, MRR 0.69 | 94% found, MRR 0.90 |
| `autodan-lll.jsonl` (19, whole repo, including 3 MB of result JSON) | 68% found, MRR 0.62 | 100% found, MRR 0.89 |

Flow questions also list in `need` every piece of code an answer needs
(`path::Class.method`, `path#L10-20`, or a list of alternatives). **cover**
is the share of those pieces whose code is in what fits in the model's
context (8192 tokens); **full** is the share of questions with all of them.

| Flow questions | code | routed, no flow | routed with flow |
|---|---|---|---|
| tuned on while building it (6, AutoDAN) | 13% cover, 0% full | 34%, 0% | 96%, 83% |
| written before running, first run (13, both repos) | 36%, 15% | 48%, 23% | 59%, 23% |
| the same 13 after general fixes | 36%, 15% | 48%, 23% | 65%, 31% |
| written after it was finished, run once (7, both repos) | 64%, 29% | 79%, 43% | 73%, 43% |

So it helps a lot where the flow is found, and somewhat on unseen
questions; on the last set it lost on one question (anchored on a helper,
`base64_decode`, instead of where the payload is loaded). Both routes send
about the same amount of text (16–18k characters).

The gain is on broad questions; specific ones are unchanged, since their
top results are the same code search (with data files ranked lower). Part of the broad gain is by design:
the repository summary always comes first and counts as a right answer, so
these numbers say the summary is reached, not that it is good. Read it with
`cei-analyze <repo folder> --show repo`.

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

## Codemaps (one flow through the code)

A codemap follows one flow: it starts at a function and lists the calls it
makes in the order they appear, then the calls those make, as numbered
steps with links to the code, a diagram, and a sentence per step from the
local LLM (or the docstrings, without one). In a chat, ask for it:

```
Can you make a codemap about the repository?     # starts at the main entry point
Make a codemap of how an attack is scored        # starts at the best-matching code
codemap of Orchestrator.run                      # starts where you say (also `name`, name(), file.py)
```

The notebook window shows the diagram and steps inline; the terminal chat
prints the steps. Both save `<repo folder>/codemaps/<start>.md` (Mermaid
diagram, which GitHub renders) and `<start>.html` (opens in any browser).
From the command line:

```bash
cei-codemap -d rag_data --repo SciMathist/AutoDAN-LLL                       # main entry point
cei-codemap -d rag_data --repo SciMathist/AutoDAN-LLL "how is an attack scored"
cei-codemap -d rag_data --repo SciMathist/AutoDAN-LLL --from Summarizer --llm qwen2.5-coder:7b
```

Where it starts: a name in the request if there is one (a plain English
word like "attack" is not taken as a name); for the whole repository, the
entry point that reaches the most code (project scripts before deployment,
test and example scripts); otherwise the retrieved code that matches best,
preferring functions that drive a larger flow. Each function appears once
(a later call to it says "also calls step N"); constructors are shown but not
expanded; classes without methods (dataclasses) are left out. `--depth` and
`--steps` (default 4 and 32) bound the walk. Python only for now.

## Tests

```bash
pytest
```

## Roadmap

1. **Basic RAG:** ~~embed chunks~~, ~~answer with a local LLM~~, ~~chat memory~~, ~~evaluation set~~ (done); next: keyword search and reranking.
2. **Repo understanding:** ~~code graph~~, ~~file/folder/repo summaries~~, ~~routing~~, ~~codemaps~~, ~~flow-guided retrieval~~ (done); next: better flow starts (where search picks the wrong function).
3. **Git history:** commits, diffs, authors and dates per file and function (the temporal part).
4. **Agents:** an LLM that picks between vector search, graph queries and history lookups.
