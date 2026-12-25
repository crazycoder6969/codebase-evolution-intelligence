"""Tests for the repo-understanding pieces: ingest filters, permalinks, the
code graph, summary cards, routed retrieval and cei-eval. All offline, with
the fake bag-of-words embedder from test_embed."""

import json
from pathlib import Path

import numpy as np
import pytest

from cei.embed.run import embed_repo
from cei.eval.run import evaluate, format_report, load_questions, matches
from cei.generate.base import LLM
from cei.generate.prompt import source_label, source_url
from cei.graph.build import CodeGraph, build_graph
from cei.ingest.github_to_rag import Settings, iter_files, should_skip_file
from cei.retrieve.routed import Router, classify, retrieve
from cei.retrieve.simple import Hit, SimpleIndex
from cei.summarize.cards import build_cards, doc_outline, plain
from cei.summarize.run import analyze_repo
from tests.test_embed import FakeEmbedder

# ---------------------------------------------------------------------------
# Ingest filters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    ".env", ".env.local", ".env.production", "prod.env", ".envrc", "server.pem", "tls.key",
    "id_rsa", "id_ed25519.pub", ".netrc", ".npmrc", ".pypirc", "credentials.json", "secrets.yaml",
    "uv.lock", "poetry.lock", "Cargo.lock", "package-lock.json", "pnpm-lock.yaml",
    "app.min.js", "style.min.css", "bundle.js.map", "vendor.bundle.js",
])
def test_secrets_and_generated_files_are_skipped(name):
    assert should_skip_file(name)


@pytest.mark.parametrize("name", ["app.py", "README.md", "environment.yml", "keys.py", "lockfile.py",
                                  "settings.yaml", "package.json", "envs.md"])
def test_normal_files_are_kept(name):
    assert not should_skip_file(name)


def make_tree(root: Path, files: list[str]) -> Path:
    for f in files:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {f}\nx = 1\n")
    return root


def listed(root: Path, s: Settings) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in iter_files(root, s))


TREE = ["README.md", "setup.py", ".env", "sub/.env.local", "id_rsa", "uv.lock",
        "src/pkg/a.py", "src/pkg/tests/test_a.py", "src/other/b.py", "tests/test_b.py",
        "docs/guide.md", "docs/old/legacy.md"]


def test_iter_files_skips_secrets(tmp_path):
    files = listed(make_tree(tmp_path, TREE), Settings())
    assert ".env" not in files and "sub/.env.local" not in files
    assert "id_rsa" not in files and "uv.lock" not in files
    assert "src/pkg/a.py" in files and "docs/old/legacy.md" in files


def test_exclude_dir_by_name_and_by_path(tmp_path):
    root = make_tree(tmp_path, TREE)
    files = listed(root, Settings(exclude_dirs=["tests", "docs/old"]))
    assert "tests/test_b.py" not in files and "src/pkg/tests/test_a.py" not in files
    assert "docs/old/legacy.md" not in files and "docs/guide.md" in files


def test_include_dir_keeps_root_files(tmp_path):
    root = make_tree(tmp_path, TREE)
    files = listed(root, Settings(include_dirs=["src/pkg"]))
    assert files == ["README.md", "setup.py", "src/pkg/a.py", "src/pkg/tests/test_a.py"]
    files = listed(root, Settings(include_dirs=["src/pkg"], exclude_dirs=["tests"]))
    assert files == ["README.md", "setup.py", "src/pkg/a.py"]


# ---------------------------------------------------------------------------
# A small repository used by the rest of the tests
# ---------------------------------------------------------------------------

META = {"repo": "o/r", "url": "https://github.com/o/r", "commit": "abc123", "branch": "main"}

FILES = {
    "README.md": "# Widgets\n\n![badge](x.svg)\n\nWidgets builds and renders widget trees.\n\n"
                 "## Install\n\npip install widgets\n\n## Usage\n\nCall build().\n",
    "pyproject.toml": '[project]\nname = "widgets"\ndescription = "Build and render widget trees."\n'
                      '[project.scripts]\nwidgets = "widgets.cli:main"\n',
    "src/widgets/__init__.py": '"""Widget toolkit."""\nfrom .core import Widget\n',
    "src/widgets/core.py": '"""Core widget classes."""\n\n\nclass Widget:\n    """A thing on screen."""\n\n'
                           '    def render(self):\n        return paint(self)\n\n\n'
                           'def paint(widget):\n    """Draw a widget."""\n    return "painted"\n',
    "src/widgets/button.py": 'from widgets.core import Widget\nimport json\n\n\nclass Button(Widget):\n'
                             '    """A clickable widget."""\n\n    def click(self):\n        return self.render()\n',
    "src/widgets/cli.py": 'import argparse\nfrom . import button\n\n\ndef main():\n'
                          '    b = button.Button()\n    print(b.click())\n\n\n'
                          'if __name__ == "__main__":\n    main()\n',
    "src/widgets/json.py": '"""Not the standard library json."""\n',
    "docs/design.rst": "Design\n======\n\nOverview\n--------\n\nWidgets are drawn by :func:`.paint`, "
                       "see\n:class:`Widget` for details.\n\n.. code-block:: python\n\n    ignored()\n",
}


def documents():
    out = []
    for path, text in FILES.items():
        lang = {"py": "python", "md": "markdown", "rst": "rst", "toml": "toml"}[path.rsplit(".", 1)[1]]
        out.append({"id": f"o/r:{path}", "text": text,
                    "metadata": {**META, "path": path, "language": lang, "lines": text.count("\n") + 1}})
    return out


def write_repo(repo_dir: Path) -> Path:
    """documents.jsonl + chunks.jsonl (one chunk per file), as cei-ingest writes them."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    docs = documents()
    with open(repo_dir / "documents.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    with open(repo_dir / "chunks.jsonl", "w") as f:
        for d in docs:
            m = d["metadata"]
            f.write(json.dumps({
                "id": f"o/r:{m['path']}:1-{m['lines']}:0",
                "text": f"Repository: o/r\nFile: {m['path']}\n\n{d['text']}",
                "metadata": {**META, "path": m["path"], "language": m["language"], "start_line": 1,
                             "end_line": m["lines"], "chunk_index": 0, "symbol": None}}) + "\n")
    return repo_dir


# ---------------------------------------------------------------------------
# Code graph
# ---------------------------------------------------------------------------

@pytest.fixture
def graph():
    return CodeGraph(build_graph(documents()))


def edges(graph, kind):
    return {(e["source"], e["target"]) for e in graph.data["edges"] if e["kind"] == kind}


def test_graph_nodes_and_defines(graph):
    assert graph.nodes["src/widgets/core.py::Widget"]["kind"] == "class"
    assert graph.nodes["src/widgets/core.py::Widget.render"]["start_line"] == 7
    assert graph.nodes["src/widgets/core.py::paint"]["doc"] == "Draw a widget."
    assert graph.nodes["src/widgets/core.py"]["doc"] == "Core widget classes."
    assert ("src/widgets/core.py", "src/widgets/core.py::Widget") in edges(graph, "defines")


def test_graph_imports_resolve_absolute_and_relative(graph):
    imports = edges(graph, "imports")
    assert ("src/widgets/button.py", "src/widgets/core.py") in imports      # from widgets.core import
    assert ("src/widgets/__init__.py", "src/widgets/core.py") in imports    # from .core import
    assert ("src/widgets/cli.py", "src/widgets/button.py") in imports       # from . import button
    # "import json" is the standard library, not src/widgets/json.py
    assert ("src/widgets/button.py", "src/widgets/json.py") not in imports
    assert "json" in graph.data["external_imports"]["src/widgets/button.py"]


def test_graph_inherits_and_calls(graph):
    assert ("src/widgets/button.py::Button", "src/widgets/core.py::Widget") in edges(graph, "inherits")
    calls = edges(graph, "calls")
    assert ("src/widgets/core.py::Widget.render", "src/widgets/core.py::paint") in calls
    assert ("src/widgets/cli.py::main", "src/widgets/button.py::Button") in calls     # button.Button()


def test_graph_entry_points_and_queries(graph):
    eps = graph.data["entry_points"]
    main = next(e for e in eps if e["kind"] == "__main__")
    assert main["path"] == "src/widgets/cli.py" and main["node"] == "src/widgets/cli.py::main"
    script = next(e for e in eps if e["kind"] == "script")
    assert script["name"] == "widgets" and script["node"] == "src/widgets/cli.py::main"
    assert graph.imported_by("src/widgets/core.py") == ["src/widgets/__init__.py", "src/widgets/button.py"]
    assert graph.node_at("src/widgets/core.py", 8)["id"] == "src/widgets/core.py::Widget.render"
    assert graph.most_imported(1) == [("src/widgets/core.py", 2)]


def test_graph_survives_syntax_errors():
    docs = documents() + [{"id": "o/r:bad.py", "text": "def (:\n",
                           "metadata": {**META, "path": "bad.py", "language": "python"}}]
    assert build_graph(docs)["parse_errors"] == ["bad.py"]


# ---------------------------------------------------------------------------
# Summary cards
# ---------------------------------------------------------------------------

def test_markdown_and_rst_outlines():
    md = doc_outline(FILES["README.md"])
    assert md[0] == (1, "Widgets", "Widgets builds and renders widget trees.")
    assert [h for _, h, _ in md] == ["Widgets", "Install", "Usage"]
    rst = doc_outline(FILES["docs/design.rst"], rst=True)
    assert rst[0][:2] == (1, "Design") and rst[1][:2] == (2, "Overview")
    assert rst[1][2] == "Widgets are drawn by paint, see Widget for details."   # roles cleaned, code skipped


def test_plain_removes_markup():
    assert plain("Uses :class:`~pkg.Signer` and ``x`` see [docs](http://x)") == "Uses pkg.Signer and x see docs"


def test_cards(graph):
    cards = {(c.level, c.path): c for c in build_cards(documents(), graph)}
    core = cards[("file", "src/widgets/core.py")].text
    assert "Purpose: Core widget classes." in core
    assert "class Widget: A thing on screen." in core
    assert "Used by: src/widgets/__init__.py, src/widgets/button.py" in core
    assert "Entry point: runs as a script, console command `widgets`" in cards[("file", "src/widgets/cli.py")].text

    folder = cards[("folder", "src/widgets")].text
    assert "Purpose: Widget toolkit." in folder                         # from __init__.py's docstring
    assert "- core.py: Core widget classes." in folder

    repo = cards[("repo", "__repo__")].text
    assert "Description: Build and render widget trees." in repo
    assert "README: Widgets - Widgets builds and renders widget trees." in repo
    assert "src/widgets/ — Widget toolkit." in repo
    assert "widgets -> widgets.cli:main" in repo
    assert "docs/design.rst - Overview: Widgets are drawn by paint" in repo


# ---------------------------------------------------------------------------
# Analyze, embed, route
# ---------------------------------------------------------------------------

@pytest.fixture
def repo(tmp_path):
    repo_dir = write_repo(tmp_path / "o__r")
    analyze_repo(repo_dir)
    embed_repo(repo_dir, FakeEmbedder())
    return tmp_path


def test_analyze_writes_graph_and_summaries(repo):
    records = [json.loads(line) for line in open(repo / "o__r" / "summaries.jsonl")]
    levels = sorted({r["metadata"]["level"] for r in records})
    assert levels == ["file", "folder", "repo"]
    rec = next(r for r in records if r["metadata"]["level"] == "repo")
    assert rec["id"] == "o/r:summary:repo:__repo__" and rec["metadata"]["kind"] == "summary"
    assert (repo / "o__r" / "graph.json").is_file()


def test_index_holds_chunks_and_summaries(repo):
    index = SimpleIndex.load(repo, "fake")
    kinds = [c["metadata"].get("kind", "chunk") for c in index.chunks]
    assert kinds.count("chunk") == len(FILES) and kinds.count("summary") > len(FILES)
    assert index.repo_dirs == {"o/r": repo / "o__r"}
    only = index.mask("code", lambda c: c["metadata"].get("kind") != "summary")
    hits = index.search(FakeEmbedder().embed_query("widget"), 50, only=only)
    assert len(hits) == len(FILES) and all(h.chunk["metadata"].get("kind") != "summary" for h in hits)


@pytest.mark.parametrize("question, route", [
    ("What is this repository for?", "broad"),
    ("How is the project organised?", "broad"),
    ("Give me an overview of the architecture", "broad"),
    ("Where should I start reading?", "broad"),
    ("How does the button render?", "specific"),
    ("What does `paint` do?", "specific"),
    ("What is the purpose of render_tree?", "specific"),
    ("Give me an overview of core.py", "specific"),
    ("what is the summary function used for", "specific"),
])
def test_classify(question, route):
    assert classify(question) == route


def test_broad_question_puts_repo_summary_first(repo):
    index = SimpleIndex.load(repo, "fake")
    hits = retrieve("What is this repository for?", FakeEmbedder(), index, k=4)
    assert hits[0].chunk["id"] == "o/r:summary:repo:__repo__" and hits[0].note == "repo summary"
    assert all(h.chunk["metadata"].get("kind") == "summary" or h.chunk["metadata"]["language"] in
               ("markdown", "rst") for h in hits)


def test_specific_question_adds_graph_neighbours_and_file_summary(repo):
    index = SimpleIndex.load(repo, "fake")
    router = Router(index, FakeEmbedder(), neighbours=2, min_relative_score=0)
    hits = router.retrieve("clickable click(self):", k=1)
    assert hits[0].chunk["metadata"]["path"] == "src/widgets/button.py"
    notes = {h.chunk["metadata"]["path"]: h.note for h in hits[1:]}
    assert notes["src/widgets/core.py"] == "graph neighbour of src/widgets/button.py"   # Button inherits Widget
    assert any(n == "file summary" for n in notes.values())


def test_plain_retrieval_still_available(repo):
    index = SimpleIndex.load(repo, "fake")
    hits = retrieve("What is this repository for?", FakeEmbedder(), index, k=3, routed=False)
    assert len(hits) == 3 and not any(h.note for h in hits)


def test_routing_without_summaries_falls_back(tmp_path):
    repo_dir = write_repo(tmp_path / "o__r")       # not analyzed: no summaries, no graph
    embed_repo(repo_dir, FakeEmbedder())
    index = SimpleIndex.load(tmp_path, "fake")
    hits = retrieve("What is this repository for?", FakeEmbedder(), index, k=3)
    assert len(hits) == 3


# ---------------------------------------------------------------------------
# Labels and permalinks
# ---------------------------------------------------------------------------

def hit(**meta):
    return Hit(1.0, {"id": "x", "text": "", "metadata": {**META, **meta}})


def test_source_url():
    assert source_url(hit(path="src/a b.py", start_line=3, end_line=9)) == \
        "https://github.com/o/r/blob/abc123/src/a%20b.py#L3-L9"
    assert source_url(hit(path="README.md", start_line=None)) == "https://github.com/o/r/blob/abc123/README.md"
    assert source_url(hit(path="src", kind="summary", level="folder")) == "https://github.com/o/r/tree/abc123/src"
    assert source_url(hit(path="__repo__", kind="summary", level="repo")) == "https://github.com/o/r/tree/abc123"
    assert source_url(Hit(1.0, {"metadata": {"repo": "o/r", "path": "a.py"}})) is None


def test_summary_labels():
    assert source_label(hit(path="__repo__", kind="summary", level="repo")) == "o/r repository summary"
    assert source_label(hit(path="src/a.py", kind="summary", level="file")) == "o/r src/a.py (file summary)"


# ---------------------------------------------------------------------------
# Optional LLM summaries
# ---------------------------------------------------------------------------

class CountingLLM(LLM):
    name = "fake-llm"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, on_token=None):
        self.calls += 1
        return f"Summary number {self.calls}. More detail."


def test_llm_summaries_are_cached(tmp_path):
    repo_dir = write_repo(tmp_path / "o__r")
    llm = CountingLLM()
    stats = analyze_repo(repo_dir, llm)
    code_files = sum(1 for p in FILES if p.endswith(".py"))
    folders = 3   # docs, src, src/widgets
    assert llm.calls == stats["new_llm_calls"] == code_files + folders + 1

    again = CountingLLM()
    assert analyze_repo(repo_dir, again)["new_llm_calls"] == 0 and again.calls == 0

    stats = analyze_repo(repo_dir)            # no LLM: cached summaries are kept
    assert stats["llm_summaries"] == code_files + folders + 1
    repo_rec = [json.loads(x) for x in open(repo_dir / "summaries.jsonl")][-1]
    assert "Summary (fake-llm): Summary number" in repo_rec["text"]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_eval(repo, tmp_path):
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("# comment\n" + "\n".join(json.dumps(q) for q in [
        {"repo": "o/r", "type": "broad", "question": "What is this repository for?", "expect": ["__repo__"]},
        {"repo": "o/r", "question": "clickable click(self):", "expect": ["src/widgets/button.py"]},
    ]) + "\n")
    questions = load_questions(qfile)
    result = evaluate(questions, FakeEmbedder(), SimpleIndex.load(repo, "fake"), k=3)
    routed = result["summary"]["all"]["routed"]
    assert routed["hit"] == 1.0 and routed["mrr"] == 1.0
    assert result["rows"][1]["type"] == "specific"
    report = format_report(result, details=True)
    assert "routed hit@3" in report and "What is this repository for?" in report


def test_eval_folder_match():
    assert matches("src/widgets/core.py", ["src/widgets/"])
    assert matches("src/widgets", ["src/widgets/"])          # the folder summary
    assert not matches("src/widgetsx/a.py", ["src/widgets/"])
    assert not matches("src/a.py", ["src/b.py"])


def test_numpy_mask_search_respects_k():
    from cei.retrieve.simple import SimpleIndex as SI
    chunks = [{"id": str(i), "text": "", "metadata": {}} for i in range(5)]
    index = SI(chunks, np.eye(5, dtype=np.float32))
    only = np.array([True, False, True, False, False])
    hits = index.search(np.ones(5, dtype=np.float32), 10, only=only)
    assert [h.chunk["id"] for h in hits] == ["0", "2"]
    assert index.search(np.ones(5, dtype=np.float32), 3, only=np.zeros(5, dtype=bool)) == []


def test_rest_of_a_split_class_is_added():
    emb = FakeEmbedder()
    texts = ["class Big part one: setup config", "class Big part two: expire signature check",
             "unrelated helper code"]
    chunks = [{"id": f"c{i}", "text": t,
               "metadata": {**META, "path": "big.py", "language": "python", "start_line": 1 + 50 * i,
                            "end_line": 50 + 50 * i, "symbol": "class Big" if i < 2 else "def helper"}}
              for i, t in enumerate(texts)]
    index = SimpleIndex(chunks, emb.embed_documents(texts))
    hits = Router(index, emb, graphs={}).retrieve("setup config", k=1)
    assert [h.chunk["id"] for h in hits] == ["c0", "c1"]
    assert hits[1].note == "rest of class Big"


def test_setext_markdown_headings():
    text = "My Tool\n=======\n\nDoes things well.\n\nUsage\n-----\n\nRun it.\n\nSome text\n\n---\n\nMore.\n"
    assert doc_outline(text)[:2] == [(1, "My Tool", "Does things well."), (2, "Usage", "Run it. Some text More.")]


# ---------------------------------------------------------------------------
# Config and data files, sizes, follow-ups
# ---------------------------------------------------------------------------

MODELS_YAML = """foundation:
  model: "qwen3:8b"
  provider: "ollama"

targets:
  llava_7b:
      provider: "ollama"
      model: "llava:7b"   # vision
  hf_llama:
    provider: "huggingface"
    model: "meta-llama/Llama-3.2-3B-Instruct"
    notes: |
      model: not-a-real-value
    modalities:
      input: [text, image]
"""


def test_yaml_card_lists_keys_and_model_names():
    from cei.summarize.structured import describe
    lines = describe("config/models.yaml", "yaml", MODELS_YAML)
    assert lines[0] == "Keys: foundation (model, provider); targets (llava_7b, hf_llama)"
    assert "Values of 'model' (3 models): qwen3:8b, llava:7b, meta-llama/Llama-3.2-3B-Instruct" in lines
    assert "Values of 'provider' (2 providers): ollama, huggingface" in lines


def test_json_and_jsonl_shapes():
    from cei.summarize.structured import describe, is_data_file
    rows = [{"prompt": "p", "model": "m1", "score": 1}, {"prompt": "q", "model": "m2", "score": 0}]
    lines = describe("r/results.json", "json", json.dumps({"runs": rows, "meta": {"date": "x"}}))
    assert lines[0] == "Keys: runs (list of 2, items with: prompt, model, score); meta (date)"
    assert "Values of 'model' (2 models): m1, m2" in lines
    jsonl = "\n".join(json.dumps(r) for r in rows)
    assert describe("r/log.jsonl", "text", jsonl)[0] == "Keys: list of 2 items with keys: prompt, model, score"
    assert is_data_file("r/log.jsonl", "text", 2) and is_data_file("r/big.json", "json", 5000)
    assert not is_data_file("config.json", "json", 40)


def stats():
    return {"checkout_files": 12, "checkout_bytes": 3 * 1024 * 1024, "ingested_files": 8,
            "ingested_bytes": 20480, "ingested_lines": 900,
            "largest_types": [{"ext": ".json", "files": 3, "bytes": 2 * 1024 * 1024}]}


def test_repo_card_has_size_and_configuration():
    docs = documents() + [{"id": "o/r:config/models.yaml", "text": MODELS_YAML,
                           "metadata": {**META, "path": "config/models.yaml", "language": "yaml", "lines": 17}}]
    cards = {(c.level, c.path): c for c in build_cards(docs, CodeGraph(build_graph(docs)), stats=stats())}
    repo = cards[("repo", "__repo__")].text
    assert "Size: 3,145,728 bytes (3.0 MB) in 12 files in the checkout, .git excluded; largest file types: " \
           ".json 2.0 MB. Ingested: 8 text files, 900 lines, 20.0 KB." in repo
    assert "- config/models.yaml: Values of 'model' (3 models): qwen3:8b, llava:7b" in repo
    assert cards[("file", "config/models.yaml")].kind == "config"
    assert cards[("folder", "config")].kind == "data"            # holds no code or docs


@pytest.mark.parametrize("question, route", [
    ("How many bytes in this repo?", "broad"),
    ("How big is the project?", "broad"),
    ("What are the different LLMs used in this agentic AI project?", "broad"),
    ("Which models are configured as targets?", "broad"),
    ("Which models does `load_model` accept?", "specific"),
])
def test_classify_size_and_inventory(question, route):
    assert classify(question) == route


def test_follow_up_keeps_route():
    from cei.retrieve.routed import follow_up_route, is_follow_up
    assert is_follow_up("Can you estimate it though?")
    assert follow_up_route("Can you estimate it though?", "broad") == "broad"
    assert follow_up_route("Which file is it in?", "specific") == "specific"
    assert not is_follow_up("How does the scorer decide the jailbreak score of a response?")
    assert follow_up_route("What is this repository for?", "specific") == "broad"


def test_data_files_ranked_down_and_copies_skipped():
    emb = FakeEmbedder()
    texts = ["model model model", "model model model", "model here", "unrelated words"]
    paths = ["results/a.json", "results/copy.json", "src/model.py", "src/other.py"]
    langs = ["json", "json", "python", "python"]
    chunks = [{"id": f"c{i}", "text": f"Repository: o/r\nFile: {p}\n\n{t}",
               "metadata": {**META, "path": p, "language": lang, "start_line": 1,
                            "end_line": 900 if lang == "json" else 20, "symbol": None}}
              for i, (t, p, lang) in enumerate(zip(texts, paths, langs))]
    index = SimpleIndex(chunks, emb.embed_documents([c["text"] for c in chunks]))
    router = Router(index, emb, graphs={}, data_penalty=0.5)
    ids = [h.chunk["id"] for h in router.retrieve("model", k=3)]
    assert ids[0] == "c2"                      # the code file beats the data file
    assert ids.count("c0") + ids.count("c1") == 1   # the copied data chunk appears once
    # a question about results does not rank data down
    assert router.retrieve("model results", k=1)[0].chunk["id"] in ("c0", "c1")


def test_chat_follow_up_stays_on_the_repo_summary(repo):
    from cei.chat.session import ChatSession
    from tests.test_chat import ScriptedLLM
    session = ChatSession("o/r", FakeEmbedder(), SimpleIndex.load(repo, "fake"), ScriptedLLM("Fine [1]."), k=3)
    session.ask("How many bytes in this repo?")
    session.ask("Can you estimate it though?")
    first, second = session.turns
    assert first.route == second.route == "broad"
    assert second.sources[0].chunk["id"] == "o/r:summary:repo:__repo__"


def test_inventory_question_pins_the_config_that_lists_models(tmp_path):
    from cei.retrieve.routed import inventory_keys
    from cei.summarize.structured import describe
    assert inventory_keys("What are the different LLMs used?") [0] == "model"
    assert inventory_keys("Which libraries does it need?")[0] == "package"
    assert describe("requirements.txt", "text", "numpy>=1.2\n# c\ntorch==2.1 ; python_version>'3'\n-e .\n") == \
        ["Values of 'package' (2 packages): numpy, torch"]

    repo_dir = write_repo(tmp_path / "o__r")
    with open(repo_dir / "documents.jsonl", "a") as f:
        f.write(json.dumps({"id": "o/r:config/models.yaml", "text": MODELS_YAML,
                            "metadata": {**META, "path": "config/models.yaml", "language": "yaml",
                                         "lines": 17}}) + "\n")
    analyze_repo(repo_dir)
    embed_repo(repo_dir, FakeEmbedder())
    hits = retrieve("Which LLMs are used?", FakeEmbedder(), SimpleIndex.load(tmp_path, "fake"), k=4)
    assert [h.note for h in hits[:2]] == ["repo summary", "config summary"]
    assert hits[1].chunk["metadata"]["path"] == "config/models.yaml"
