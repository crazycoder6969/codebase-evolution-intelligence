"""Flow-guided retrieval: classifying flow questions, the outline built from
the code graph, which chunks are sent, and the graph's type tracking that the
flows rely on (unions, aliases, argument types). Offline."""

import pytest

from cei.graph.build import CodeGraph, build_graph
from cei.retrieve.flow import build_flow, external_callers, flow_direction
from cei.retrieve.routed import Router, classify
from cei.retrieve.simple import Hit, SimpleIndex
from tests.test_codemap import documents, graph, repo  # noqa: F401  (fixtures)
from tests.test_embed import FakeEmbedder

META = {"repo": "o/t", "url": "https://github.com/o/t", "commit": "c0ffee", "branch": "main"}


def build(files):
    docs = [{"id": f"o/t:{p}", "text": t, "metadata": {**META, "path": p, "language": "python",
                                                       "lines": t.count("\n") + 1}}
            for p, t in files.items()]
    return CodeGraph(build_graph(docs))


def hit(path, start, end, score=1.0):
    return Hit(score, {"id": f"o/app:{path}:{start}", "text": "",
                       "metadata": {"repo": "o/app", "path": path, "start_line": start, "end_line": end}})


def targets(g, source):
    return sorted(e["target"].split("::")[1] for e in g.out[source] if e["kind"] == "calls")


# ---------------------------------------------------------------- classifying

@pytest.mark.parametrize("question, direction", [
    ("How does scoring work end to end?", "forward"),
    ("Walk me through how a request is handled", "forward"),
    ("What happens when an attack succeeds?", "after"),
    ("What happens after the target responds?", "after"),
    ("Which parts use the strategy library, and why?", "callers"),
    ("Who calls the Summarizer?", "callers"),
    ("Where is the target model queried?", "callers"),
    ("Where are attack results logged?", "callers"),
    ("What does this repo do?", None),
    ("What is the default timeout?", None),
])
def test_flow_direction(question, direction):
    assert flow_direction(question) == direction


def test_classify_keeps_broad_and_inventory_questions():
    assert classify("Give me an overview of the whole repo") == "broad"
    assert classify("Which models are used?") == "broad"
    assert classify("Who calls Loop.step?") == "flow"
    assert classify("How does Scorer.score decide?") == "specific"


# ---------------------------------------------------------------- graph: type tracking

def test_union_alias_and_argument_types():
    g = build({
        "t/targets.py": '''from typing import Optional, Union


class A:
    def query(self, p):
        return p


class B:
    def query(self, p):
        return p


AnyTarget = Union[A, B]


class Holder:
    def __init__(self, fast):
        self.target = A() if fast else B()
        self.maybe: Optional[A] = None

    def ask(self, p):
        return self.target.query(p)

    def ask_maybe(self, p):
        return self.maybe.query(p)


def send(t: AnyTarget, p):
    return t.query(p)


def send_pipe(t: "A | B", p):
    return t.query(p)


def relay(t, p):
    return t.query(p)


def start():
    relay(A(), "x")
''',
    })
    both = ["A.query", "B.query"]
    assert targets(g, "t/targets.py::Holder.ask") == both            # IfExp -> union
    assert targets(g, "t/targets.py::Holder.ask_maybe") == ["A.query"]  # Optional[A]
    assert targets(g, "t/targets.py::send") == both                  # alias of a Union
    assert targets(g, "t/targets.py::send_pipe") == both             # A | B
    assert targets(g, "t/targets.py::relay") == ["A.query"]          # learnt from the call in start()


# ---------------------------------------------------------------- flows from the graph

def test_external_callers_skip_the_anchor_itself(graph):
    callers = [src.split("::")[1] for src, _, _ in external_callers(graph, "app/scorer.py::Scorer.score")]
    assert callers == ["Loop.step", "rescore"]


def test_super_chaining_is_not_a_use():
    g = build({"t/base.py": '''class Base:
    def __init__(self):
        self.ready = True


class Sub(Base):
    def __init__(self):
        super().__init__()


def make():
    return Sub()
'''})
    callers = [src.split("::")[1] for src, _, _ in external_callers(g, "t/base.py::Base")]
    assert callers == ["make"]          # Sub.__init__ calling Base.__init__ does not count


def test_callers_flow_lists_each_use_with_its_line(graph):
    hits = [hit("app/scorer.py", 10, 16)]
    flow = build_flow(graph, "callers", "Who uses the Scorer?", hits)
    assert flow.anchor == "app/scorer.py::Scorer"
    assert "Loop.step" in flow.outline and "line 20" in flow.outline
    assert ("app/loop.py", 20) in flow.call_sites


def test_forward_flow_follows_calls_in_order(graph):
    hits = [hit("app/loop.py", 18, 22)]
    flow = build_flow(graph, "forward", "How does a step work end to end?", hits)
    assert flow.anchor == "app/loop.py::Loop.step"
    order = [n.split("::")[1] for n in flow.nodes]
    assert order.index("Attacker.generate") < order.index("Scorer.score") < order.index("Base.check")
    assert "called from" in flow.outline and "Loop.run" in flow.outline


# ---------------------------------------------------------------- retrieval

def router(repo):  # noqa: F811
    embedder = FakeEmbedder()
    return Router(SimpleIndex.load(repo, embedder.key, "o/app"), embedder)


def test_flow_route_sends_outline_then_code_on_the_flow(repo):  # noqa: F811
    hits = router(repo).retrieve("What happens after Loop.step runs?", 6)
    first = hits[0].chunk["metadata"]
    assert first["kind"] == "flow" and first["direction"] == "after"
    assert "Calls, in order" in hits[0].chunk["text"]
    notes = [h.note for h in hits[1:]]
    assert "on the flow" in notes
    paths = {h.chunk["metadata"]["path"] for h in hits[1:]}
    assert {"app/loop.py", "app/scorer.py"} <= paths


def test_flow_route_falls_back_without_a_graph(repo):  # noqa: F811
    embedder = FakeEmbedder()
    r = Router(SimpleIndex.load(repo, embedder.key, "o/app"), embedder, graphs={})
    hits = r.retrieve("What happens after Loop.step runs?", 6)
    assert hits and all(h.chunk["metadata"].get("kind") != "flow" for h in hits)
