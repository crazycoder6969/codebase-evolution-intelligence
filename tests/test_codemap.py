"""Codemaps: typed call resolution in the graph, tracing, choosing the start,
the LLM explanation, output formats and the chat command. Offline."""

import json

import pytest

from cei.chat.session import ChatSession
from cei.codemap.build import (build_codemap, choose_start, is_codemap_request, main_entry, named_start,
                               save, to_html, to_markdown, to_mermaid, to_svg, to_text, trace)
from cei.codemap.explain import apply_explanation, explain_prompt
from cei.embed.run import embed_repo
from cei.graph.build import GRAPH_VERSION, CodeGraph, build_graph
from cei.retrieve.simple import SimpleIndex
from tests.test_chat import ScriptedLLM
from tests.test_embed import FakeEmbedder

META = {"repo": "o/app", "url": "https://github.com/o/app", "commit": "c0ffee", "branch": "main"}

FILES = {
    "app/__init__.py": "",
    "app/records.py": '''from dataclasses import dataclass


@dataclass
class Result:
    ok: bool
''',
    "app/scorer.py": '''"""Scoring."""
from app.records import Result


class Base:
    def check(self, text):
        return "no" not in text


class Scorer(Base):
    """Scores replies."""

    def score(self, text) -> Result:
        """Score one reply."""
        ok = self.check(text)
        return Result(ok)
''',
    "app/agent.py": '''from app.scorer import Scorer


class Attacker:
    def generate(self, goal):
        """Write an attack prompt."""
        return goal + "!"


def make_scorer() -> Scorer:
    return Scorer()
''',
    "app/loop.py": '''"""The attack loop."""
from app.agent import Attacker, make_scorer
from app.scorer import Scorer


class Loop:
    """Runs attacks and scores them."""

    def __init__(self):
        self.attacker = Attacker()
        self.scorer = make_scorer()

    def run(self, goals):
        """Attack every goal."""
        for g in goals:
            self.step(g)

    def step(self, goal):
        prompt = self.attacker.generate(goal)
        verdict = self.scorer.score(prompt)
        self.log(verdict)
        self.log(verdict)

    def log(self, verdict):
        print(verdict)


def rescore(s: Scorer, text):
    return s.score(text)
''',
    "main.py": '''from app.loop import Loop


def main():
    loop = Loop()
    loop.run(["a", "b"])


if __name__ == "__main__":
    main()
''',
    "deploy/ship.py": '''def ship():
    pass


if __name__ == "__main__":
    ship()
''',
}


def documents():
    return [{"id": f"o/app:{p}", "text": t,
             "metadata": {**META, "path": p, "language": "python", "lines": t.count("\n") + 1}}
            for p, t in FILES.items()]


@pytest.fixture
def graph():
    return CodeGraph(build_graph(documents()))


def calls(graph, source):
    return [e["target"].split("::")[1] for e in sorted(graph.out[source], key=lambda e: e.get("line") or 0)
            if e["kind"] == "calls"]


# ---------------------------------------------------------------- graph: call resolution

def test_calls_through_typed_attributes_and_locals(graph):
    assert graph.data["version"] == GRAPH_VERSION
    # self.attacker = Attacker(); self.scorer = make_scorer() -> Scorer (return annotation)
    assert calls(graph, "app/loop.py::Loop.step") == ["Attacker.generate", "Scorer.score", "Loop.log"]
    # loop = Loop(); loop.run(...)
    assert calls(graph, "main.py::main") == ["Loop", "Loop.run"]
    # annotated parameter
    assert calls(graph, "app/loop.py::rescore") == ["Scorer.score"]
    # inherited method through self
    assert calls(graph, "app/scorer.py::Scorer.score") == ["Base.check", "Result"]


def test_call_edges_carry_their_line(graph):
    e = next(e for e in graph.out["app/loop.py::Loop.step"] if e["target"].endswith("Attacker.generate"))
    assert e["line"] == 19


def test_entry_points_record_what_they_start(graph):
    eps = {e["path"]: e for e in graph.data["entry_points"]}
    assert eps["main.py"]["node"] == "main.py::main"
    assert eps["deploy/ship.py"]["node"] == "deploy/ship.py::ship"


# ---------------------------------------------------------------- tracing

def test_trace_follows_calls_in_order(graph):
    steps, truncated = trace(graph, "main.py::main")
    assert [(s.number, s.name, s.depth, s.parent) for s in steps] == [
        (1, "main", 0, None),
        (2, "Loop", 1, 1),
        (3, "Loop.run", 1, 1),
        (4, "Loop.step", 2, 3),
        (5, "Attacker.generate", 3, 4),
        (6, "Scorer.score", 3, 4),
        (7, "Base.check", 4, 6),
        (8, "Loop.log", 3, 4),
    ]
    assert steps[1].created and not truncated
    # Result is a dataclass without methods: left out as noise
    assert all(s.name != "Result" for s in steps)


def test_trace_limits(graph):
    steps, truncated = trace(graph, "main.py::main", max_steps=3)
    assert len(steps) == 3 and truncated
    steps, _ = trace(graph, "main.py::main", max_depth=1)
    assert [s.name for s in steps] == ["main", "Loop", "Loop.run"]


def test_repeated_calls_are_noted_once(graph):
    steps, _ = trace(graph, "app/loop.py::rescore")
    assert [s.name for s in steps] == ["rescore", "Scorer.score", "Base.check"]
    g = CodeGraph(build_graph(documents()))
    g.out["app/loop.py::Loop.step"].append({"source": "app/loop.py::Loop.step", "target": "app/agent.py::Attacker.generate",
                                             "kind": "calls", "line": 99})
    steps, _ = trace(g, "app/loop.py::Loop.step")
    assert steps[0].also_calls == [2]


# ---------------------------------------------------------------- where to start

def test_whole_repo_request_starts_at_the_main_entry_point(graph):
    assert main_entry(graph)[0] == "main.py::main"        # deploy/ scripts come after project ones
    node, why = choose_start(graph, "Can you make a codemap about the repository?")
    assert node == "main.py::main" and "main.py" in why


@pytest.mark.parametrize("request_, expected", [
    ("codemap of Loop.step", "app/loop.py::Loop.step"),
    ("codemap of `step`", "app/loop.py::Loop.step"),
    ("trace the calls from make_scorer", "app/agent.py::make_scorer"),
    ("codemap of the Scorer", "app/scorer.py::Scorer"),
    ("codemap of main.py", "main.py::main"),
])
def test_named_start(graph, request_, expected):
    assert named_start(graph, request_) == expected


def test_plain_words_are_not_names(graph):
    # "step" and "score" are functions, but here they are just English
    assert named_start(graph, "codemap of each step of how a reply gets a score") is None


def test_topic_request_uses_retrieved_code(graph):
    class H:
        def __init__(self, path, line):
            self.chunk = {"metadata": {"path": path, "start_line": line, "end_line": line + 3}}
    hits = [H("app/scorer.py", 12), H("app/loop.py", 18)]
    node, why = choose_start(graph, "codemap of how replies are judged", hits)
    assert node == "app/scorer.py::Scorer.score" and "matches the request" in why
    # retrieval only runs when needed
    asked = []
    choose_start(graph, "codemap of the whole repository", lambda: asked.append(1) or hits)
    assert asked == []


def test_unknown_start_is_an_error(graph):
    with pytest.raises(ValueError):
        build_codemap(graph, "", start="NoSuchThing")


@pytest.mark.parametrize("text", ["Can you make a codemap about the repository?", "code map of X",
                                  "show me the call graph of run", "trace the flow of scoring",
                                  "walk me through the execution"])
def test_codemap_requests(text):
    assert is_codemap_request(text)


@pytest.mark.parametrize("text", ["What does the map function do?", "How is the code structured?",
                                  "Which LLMs are used?"])
def test_other_questions_are_not_codemap_requests(text):
    assert not is_codemap_request(text)


# ---------------------------------------------------------------- explanation and output

def test_explanation_is_parsed_into_the_steps(graph):
    cm = build_codemap(graph, start="Loop.step")
    sources = {d["metadata"]["path"]: d["text"] for d in documents()}
    prompt = explain_prompt(cm, sources)
    assert "Step 2: Attacker.generate in app/agent.py (calls it from step 1)" in prompt
    assert "The 5 steps to explain:\n1. Loop.step\n2. Attacker.generate\n" in prompt
    assert 'return goal + "!"' in prompt
    n = apply_explanation(cm, "Overview: One attack round.\nIt runs once per goal.\n"
                              "1. **Loop.step**: Runs one round.\nStep 2: `generate` - writes the prompt\n"
                              "9. not a step\n"
                              "4. Loop.log: a merged line naming another step is dropped\n")
    assert n == 2
    assert apply_explanation(cm, "5. Loop.log in app/loop.py (calls it from step 1): prints it") == 1
    assert cm.steps[4].text == "prints it"
    assert cm.overview == "One attack round. It runs once per goal."
    assert cm.steps[0].text == "Runs one round."
    assert cm.steps[1].text == "writes the prompt"
    assert cm.steps[2].text == "Score one reply."         # kept its docstring
    assert cm.steps[3].text == ""                          # Base.check: the line named Loop.log


def test_outputs(graph, tmp_path):
    cm = build_codemap(graph, "codemap of the repository")
    mermaid = to_mermaid(cm)
    assert mermaid.startswith("flowchart TD") and 's1 -->|1| s2' in mermaid and 's1 -->|2| s3' in mermaid
    assert 'subgraph file0["main.py"]' in mermaid
    md = to_markdown(cm)
    assert "```mermaid" in md
    assert "[app/loop.py:13-16](https://github.com/o/app/blob/c0ffee/app/loop.py#L13-L16)" in md
    assert "creates `Loop`" in md
    text = to_text(cm)
    assert "    4. Loop.step  [app/loop.py:18-22]" in text
    svg = to_svg(cm)
    assert svg.startswith("<svg") and svg.count("<rect") >= len(cm.steps) and "<script" not in svg
    assert 'href="https://github.com/o/app/blob/c0ffee/main.py#L4-L6"' in svg
    assert to_html(cm).startswith("<!DOCTYPE html>") and "<svg" in to_html(cm, standalone=False)
    md_path, html_path = save(cm, tmp_path / "maps")
    assert md_path.name == "main.md" and html_path.read_text().startswith("<!DOCTYPE html>")


# ---------------------------------------------------------------- chat

@pytest.fixture
def repo(tmp_path):
    from cei.summarize.run import analyze_repo
    repo_dir = tmp_path / "o__app"
    repo_dir.mkdir()
    docs = documents()
    with open(repo_dir / "documents.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    with open(repo_dir / "chunks.jsonl", "w") as f:
        for d in docs:
            m = d["metadata"]
            f.write(json.dumps({"id": f"o/app:{m['path']}", "text": d["text"],
                                "metadata": {**META, "path": m["path"], "language": "python", "start_line": 1,
                                             "end_line": m["lines"], "symbol": None}}) + "\n")
    analyze_repo(repo_dir)
    embed_repo(repo_dir, FakeEmbedder())
    return tmp_path


def test_chat_makes_a_codemap(repo):
    embedder = FakeEmbedder()
    index = SimpleIndex.load(repo, embedder.key, "o/app")
    llm = ScriptedLLM("Overview: Runs the attack loop.\n1. main: Starts the program.\n3. Loop.run: Runs every goal.")
    session = ChatSession("o/app", embedder, index, llm)
    streamed = []
    answer = session.ask("Can you make a codemap about the repository?", on_token=streamed.append)
    assert "Codemap: main" in answer.text and "Runs every goal." in answer.text
    assert "<svg" in answer.html and len(answer.files) == 2 and all(f.is_file() for f in answer.files)
    assert answer.files[0].parent == repo / "o__app" / "codemaps"
    assert streamed[0].startswith("Mapping 8 steps from main")
    # the model got the code of the steps, and the turn is remembered for follow-ups
    assert "Step 4: Loop.step" in llm.calls[0][1]["content"]
    assert session.turns[-1].question.startswith("Can you make a codemap")
    # an ordinary question still goes through retrieval
    session.ask("What does Scorer do?")
    assert len(llm.calls) == 2 and "codemap" not in llm.calls[1][-1]["content"].lower()


def test_notebook_window_shows_the_codemap(repo):
    pytest.importorskip("ipywidgets")
    from cei.chat.notebook import ChatWindow
    from cei.chat.session import RepoChat

    chat = RepoChat(repo, embedder=FakeEmbedder(), llm=ScriptedLLM("Overview: <b>loop</b>\n1. main: Starts."))
    window = ChatWindow(chat, "https://github.com/o/app")
    window.new_chat()
    window.question.value = "make a codemap of the repository"
    window.send()
    reply = window.messages.children[1].value
    assert "<svg" in reply and "Codemap: main" in reply and "Saved " in reply
    assert "<b>loop</b>" not in reply and "&lt;b&gt;loop&lt;/b&gt;" in reply     # model text is escaped


def test_codemap_query_drops_the_codemap_words():
    from cei.codemap.build import codemap_query
    assert codemap_query("Can you make a codemap of how an attack is scored?") == \
        "Can you make a of how an attack is scored?"
    assert codemap_query("codemap") == "codemap"


def test_side_folders_rank_lower(graph):
    class H:
        def __init__(self, path, line):
            self.chunk = {"metadata": {"path": path, "start_line": line, "end_line": line + 1}}
    # deploy/ship.py is the top hit, but deployment scripts rank lower than project code
    node, _ = choose_start(graph, "codemap of shipping", [H("deploy/ship.py", 1), H("app/loop.py", 13)])
    assert node == "app/loop.py::Loop.run"


def test_retrieved_start_prefers_flows_named_like_the_request(graph):
    class H:
        def __init__(self, path, line):
            self.chunk = {"metadata": {"path": path, "start_line": line, "end_line": line + 1}}
    # records.Result (a dataclass) is the top hit but calls nothing; Loop.run drives a bigger
    # flow, but the request is about scoring
    hits = [H("app/records.py", 5), H("app/loop.py", 13), H("app/scorer.py", 12)]
    node, _ = choose_start(graph, "codemap of how a reply is scored", hits)
    assert node == "app/scorer.py::Scorer.score"
