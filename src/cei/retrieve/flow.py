"""Flow-guided retrieval: follow the code graph to the chunks a question needs.

Similarity search finds code that looks like the question. Questions about
how parts connect need code that is connected to it instead:

forward   "How does scoring work end to end?"
          -> the calls from the code the question is about, in order
after     "What happens when an attack succeeds?"
          -> where that code is called from (the branch that triggers it),
             then what it calls
callers   "Which parts use the strategy library, and why?"
          -> the functions that create it or call its methods, with the line
             of each use

The model gets a short outline of the path first (names, files, lines, call
order: it costs little and shows how the pieces connect), then the code of
the steps that best match the question, in flow order, then the best plain
search hits as a safety net.

The anchor (where the path starts) is found by ordinary search plus the
same rules as codemaps (cei.codemap.build). If search lands in the wrong
place, the path is wrong too. Calls through dicts, queues, callbacks or
objects chosen at run time are not in the graph.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from cei.codemap.build import _stems, nodes_in_span, reach, retrieved_start, stem, trace
from cei.graph.build import CodeGraph
from cei.retrieve.simple import Hit

FORWARD = re.compile(
    r"\b(end[- ]to[- ]end|step[- ]by[- ]step|start to (finish|end)|from (the )?(start|beginning)|"
    r"(whole|full|entire|complete) (flow|process|pipeline|path|lifecycle|life cycle)|"
    r"(walk|go|take) (me )?through how|flow of|"
    r"how does (the |a |an |this |each )?[\w\s-]{2,60}? (work|happen|flow|run|proceed))\b",
    re.IGNORECASE)
AFTER = re.compile(
    r"\b(what happens (when|after|if|once|next|then|before)|what (comes|runs|is called) (after|next|before)|"
    r"what (does|do) [\w\s-]{1,40}? do (after|when|once|if)|(after|once|when) [\w\s-]{1,50}? "
    r"(succeeds?|fails?|finishes|completes|is done|returns|responds), what)\b",
    re.IGNORECASE)
CALLERS = re.compile(
    r"\b((who|what|which( \w+)?( parts?| modules?| files?| classes?| functions?| code| components?| places?"
    r"| agents?)?) (uses?|calls?|depends? on|relies on|imports?|invokes?|creates?|instantiates?|reads?|needs?)\b|"
    r"where (is|are|does|do) [\w\s.`()-]{1,60}? (used|called|invoked|created|instantiated|imported|queried|"
    r"triggered|started|launched|initiali[sz]ed|constructed|logged|saved|stored|written|recorded|persisted|"
    r"get (used|called|created))|"
    r"(used|called|invoked|created|imported) (by|from)\b|what depends on)",
    re.IGNORECASE)

# Words that only shape the question; left out when searching for the anchor.
FLOW_WORDS = re.compile(
    r"\b(end[- ]to[- ]end|step[- ]by[- ]step|from start to (finish|end)|start to finish|walk me through|"
    r"what happens( when| after| if| once| next)?|which parts?|who|uses?|used|calls?|called|work|works|"
    r"and why|why|flow|whole|full|entire|process)\b", re.IGNORECASE)

OUTLINE_NOTE = ("Code flow for this question, read from the code graph: calls in the order they appear "
                "in the code. Calls made through dicts, queues, callbacks or objects chosen at run time "
                "are not shown.")


def flow_direction(question: str) -> str | None:
    """'callers', 'after', 'forward' or None."""
    if CALLERS.search(question):
        return "callers"
    if AFTER.search(question):
        return "after"
    if FORWARD.search(question):
        return "forward"
    return None


def anchor_query(question: str) -> str:
    q = re.sub(r"\s+", " ", FLOW_WORDS.sub(" ", question)).strip(" ?,.")
    return q if len(q) >= 3 else question


@dataclass
class Flow:
    direction: str
    anchor: str
    outline: str
    nodes: list[str]                  # functions whose code helps, in flow order
    call_sites: list[tuple[str, int]]  # (path, line) of uses, for the callers direction


def _node_label(graph: CodeGraph, nid: str) -> str:
    n = graph.nodes[nid]
    return f"{nid.split('::', 1)[1]} ({n['path']}:{n['start_line']}-{n['end_line']})"


def _doc(graph: CodeGraph, nid: str) -> str:
    doc = graph.nodes[nid].get("doc") or ""
    return f" - {doc}" if doc else ""


def owner(graph: CodeGraph, nid: str) -> str:
    """The class a method belongs to, else the node itself."""
    qual = nid.split("::", 1)[1]
    parent = nid.rsplit(".", 1)[0]
    return parent if "." in qual and parent in graph.nodes else nid


WHERE_VERB = re.compile(r"\bwhere (?:is|are|does|do) [\w\s.`()-]{1,60}? (\w+ed)\b", re.IGNORECASE)
CREATES = re.compile(r"\b(creates?|created|instantiates?|instantiated|constructs?|constructed|"
                     r"initiali[sz](es?|ed)|builds?|built|makes?)\b", re.IGNORECASE)


def subclasses(graph: CodeGraph, cls: str) -> list[str]:
    """Classes inheriting from `cls`, directly or not."""
    out, todo = [], [cls]
    while todo:
        c = todo.pop()
        for e in graph.into.get(c, []):
            if e["kind"] == "inherits" and e["source"] not in out and e["source"] != cls:
                out.append(e["source"])
                todo.append(e["source"])
    return out


def external_callers(graph: CodeGraph, anchor: str) -> list[tuple[str, str, int | None]]:
    """(caller, callee, line) for calls into `anchor`, in file and line order.

    For a class: calls to it or its methods, and to its subclasses and
    their methods (code calls OllamaTarget.query, not BaseTarget.query),
    from outside the class and its subclasses (super().__init__() in a
    subclass is not a use)."""
    is_class = graph.nodes[anchor]["kind"] == "class"
    family = [anchor] + (subclasses(graph, anchor) if is_class else [])
    targets = []
    for cls in family:
        targets.append(cls)
        if is_class:
            targets += [nid for nid in graph.nodes if nid.startswith(cls + ".")]
    out = []
    for t in targets:
        for e in graph.into.get(t, []):
            src = e["source"]
            inside = src == anchor or (is_class and any(src == c or src.startswith(c + ".") for c in family))
            # Sub.__init__ calling Base.__init__ (super() chaining) is not a use
            chaining = src.rsplit(".", 1)[-1] == t.rsplit(".", 1)[-1] and "." in src.split("::", 1)[1]
            if e["kind"] == "calls" and src in graph.nodes and not inside and not chaining:
                out.append((src, t, e.get("line")))
    return sorted(out, key=lambda x: (graph.nodes[x[0]]["path"], x[2] or 0))


def climb(graph: CodeGraph, anchor: str, question: str, steps: int = 3) -> str:
    """For "end to end" questions: move from the anchor up to where its part
    of the code is entered, through callers whose names share words with the
    question (parse_judge_result -> deep_score -> TextTargetScorer.score).
    It stays in the anchor's file: the entry into that part of the code,
    not the whole program (which "called from" covers)."""
    stems = _stems(question)
    for _ in range(steps):
        here = graph.nodes[anchor]["path"]
        callers = [src for src, _, _ in external_callers(graph, anchor) if graph.nodes[src]["path"] == here]
        topical = [c for c in callers if any(st in c.lower() for st in stems)]
        if not topical:
            break
        anchor = max(topical, key=lambda c: reach(graph, c))
    return anchor


def callers_anchor(graph: CodeGraph, hits, question: str) -> str | None:
    """The class or function a "who uses X" question is about: relevant, and
    used from many places."""
    stems = _stems(question)
    creating = bool(CREATES.search(question))
    # "where are results logged?": the verb names what to look for (_log_result)
    verb = WHERE_VERB.search(question)
    verb_stem = stem(verb.group(1)) if verb else None
    best, best_score = None, 0.0
    top = max((h.score for h in hits), default=0.0)
    for hit in hits:
        m = hit.chunk["metadata"]
        if m.get("kind") == "summary" or m.get("start_line") is None:
            continue
        # relevance from the similarity itself: near-equal matches count nearly the same
        relevance = math.exp((hit.score - top) / 0.1)
        for node in nodes_in_span(graph, m["path"], m["start_line"], m.get("end_line") or m["start_line"]):
            home = owner(graph, node)
            uses = external_callers(graph, node)
            if creating:                  # "who creates X": constructor calls only
                uses = [u for u in uses if graph.nodes[u[1]]["kind"] == "class"]
            # a method's own class is not a part that "uses" it
            callers = {c for c, _, _ in uses if c != home and not c.startswith(home + ".")}
            if not callers:
                continue
            here = graph.nodes[node]["path"]
            # "parts that use it" are mostly elsewhere: callers in other files
            # count fully, callers in the same file a quarter
            other = sum(1 for c in callers if graph.nodes[c]["path"] != here)
            used = other + 0.25 * (len(callers) - other)
            shared = sum(1 for st in stems if st in node.lower())
            if verb_stem and verb_stem in node.split("::", 1)[1].lower():
                shared += 1
            score = (1 + math.log2(1 + used)) * (1 + shared) * relevance
            if score > best_score:
                best, best_score = node, score
    return best


def build_flow(graph: CodeGraph, direction: str, question: str, hits) -> Flow | None:
    if direction == "callers":
        anchor = callers_anchor(graph, hits, question)
        if anchor is None:
            return None
        uses = external_callers(graph, anchor)
        lines = [OUTLINE_NOTE, "", f"Used: {_node_label(graph, anchor)}{_doc(graph, anchor)}", "",
                 "Used by (each caller, what it uses, and the line):"]
        callers: list[str] = []
        for src, tgt, line in uses:
            what = "creates" if graph.nodes[tgt]["kind"] == "class" else "calls"
            lines.append(f"- {_node_label(graph, src)} {what} {tgt.split('::', 1)[1]} at line {line}"
                         f"{_doc(graph, src)}")
            if src not in callers:
                callers.append(src)
        second = []
        for c in callers:
            for src, _, line in external_callers(graph, c)[:3]:
                if src not in callers and src not in second and len(second) < 6:
                    second.append(src)
                    lines.append(f"  - {src.split('::', 1)[1]} calls {c.split('::', 1)[1]} at line {line}")
        importers = sorted({e["source"] for e in graph.into.get(graph.nodes[anchor]["path"], [])
                            if e["kind"] == "imports"})
        if importers:
            lines += ["", "Its file is imported by: " + ", ".join(importers[:12])]
        sites = [(graph.nodes[src]["path"], line) for src, _, line in uses if line]
        return Flow(direction, anchor, "\n".join(lines), [anchor] + callers, sites)

    found = retrieved_start(graph, hits, question)
    if found is None:
        return None
    anchor = found[0]
    if direction == "forward":
        anchor = climb(graph, anchor, question)
    steps, truncated = trace(graph, anchor, max_depth=3, max_steps=18)
    lines = [OUTLINE_NOTE, ""]
    called_from = [(src, line) for src, _, line in external_callers(graph, anchor)][:4]
    if called_from:
        lines.append(f"{anchor.split('::', 1)[1]} is called from:")
        for src, line in called_from:
            lines.append(f"- {_node_label(graph, src)}, at line {line}")
        lines.append("")
    lines.append("Calls, in order (indented under their caller):")
    for s in steps:
        verb = "creates " if s.created else ""
        at = f", called at line {s.call_line}" if s.call_line and s.parent else ""
        again = f"; also calls step {', '.join(map(str, s.also_calls))} again" if s.also_calls else ""
        lines.append(f"{'  ' * s.depth}{s.number}. {verb}{_node_label(graph, s.node['id'])}{at}{again}"
                     f"{_doc(graph, s.node['id'])}")
    if truncated:
        lines.append("(more steps not shown)")
    nodes = [s.node["id"] for s in steps if not s.created]
    # where it is called from is part of the answer: the branch that triggers
    # it, and what happens to its result
    sites = [(graph.nodes[src]["path"], line) for src, line in called_from[:2] if line]
    return Flow(direction, anchor, "\n".join(lines), nodes, sites)


def flow_hits(router, question: str, qv: np.ndarray, k: int, penalize: bool) -> list[Hit] | None:
    """Hits for a flow question, or None to fall back to the specific route."""
    direction = flow_direction(question) or "forward"
    query = anchor_query(question)
    aqv = qv if query == question else router.embedder.embed_query(query)
    search = router._search(aqv, max(k, 8), router.code, penalize)
    if not search:
        return None
    repo = search[0].chunk["metadata"]["repo"]
    graph: CodeGraph | None = router.graphs.get(repo)
    if graph is None:
        return None
    flow = build_flow(graph, direction, question, [h for h in search if h.chunk["metadata"]["repo"] == repo])
    if flow is None or len(flow.nodes) < 2:
        return None

    # candidate chunks: the parts of each flow function, and the chunks holding each use
    order: dict[int, int] = {}            # position -> place in the flow
    owner_of: dict[int, str] = {}         # position -> the flow function it was taken for
    sites: list[int] = []                 # chunks holding the calls into the anchor
    for path, line in flow.call_sites:
        pos = router._chunk_at(repo, path, line)
        if pos is not None and pos not in order:
            order[pos] = len(order)
            owner_of[pos] = f"site:{path}:{line}"
            sites.append(pos)
    for nid in flow.nodes:
        n = graph.nodes[nid]
        for pos in _chunks_over(router, repo, n["path"], n["start_line"], n["end_line"]):
            if pos not in order:
                order[pos] = len(order)
                owner_of[pos] = nid
    if not order:
        return None
    sims = {pos: float(router.index.vectors[pos] @ qv) for pos in order}
    # always: the uses (up to 4) and the anchor's best-matching parts; then the
    # best-matching parts of the other steps, at most 2 per function, so one
    # long function does not fill the context
    must = sorted(sites, key=lambda p: -sims[p])[:4]
    anchor_parts = sorted((p for p in order if owner_of[p] == flow.anchor), key=lambda p: -sims[p])
    must += [p for p in anchor_parts[:2] if p not in must]
    per: dict[str, int] = {}
    for p in must:
        per[owner_of[p]] = per.get(owner_of[p], 0) + 1
    chosen = list(must)
    for p in sorted((p for p in order if p not in must), key=lambda p: -sims[p]):
        if len(chosen) >= k:
            break
        if per.get(owner_of[p], 0) < 2:
            chosen.append(p)
            per[owner_of[p]] = per.get(owner_of[p], 0) + 1
    chosen = sorted(set(chosen), key=lambda p: order[p])

    n = graph.nodes[flow.anchor]
    meta = {**search[0].chunk["metadata"], "path": n["path"], "start_line": n["start_line"],
            "end_line": n["end_line"], "kind": "flow", "symbol": flow.anchor.split("::", 1)[1], "direction": flow.direction,
            "language": "text", "chunk_index": 0}
    header = f"Repository: {repo}\nCode flow ({flow.direction}) from {flow.anchor}\n\n"   # dropped in prompts
    outline = Hit(1.0, {"id": f"{repo}:flow:{flow.direction}:{flow.anchor}", "text": header + flow.outline,
                        "metadata": meta}, f"code flow ({flow.direction})")
    plain = router._search(qv, 3, router.code, penalize)
    # the single best plain match goes right after the outline: if the flow
    # missed, the most similar code is still near the top
    hits = [outline] + plain[:1]
    seen = {h.chunk["id"] for h in hits}
    for p in chosen:
        h = router._hit(p, qv, "on the flow")
        if h.chunk["id"] not in seen:
            hits.append(h)
            seen.add(h.chunk["id"])
    for h in plain[1:]:                                          # safety net
        if h.chunk["id"] not in seen and len(hits) < k + 3:
            hits.append(h)
            seen.add(h.chunk["id"])
    return hits


def _chunks_over(router, repo: str, path: str, start: int, end: int) -> list[int]:
    """Chunks overlapping lines start..end, smallest first per start line."""
    spans = [(s, e, p) for s, e, p in router.spans.get((repo, path), []) if s <= end and e >= start]
    # a chunk that only overlaps by its header/overlap lines is not this function
    spans = [x for x in spans if min(x[1], end) - max(x[0], start) >= min(3, end - start)]
    return [p for _, _, p in sorted(spans)]
