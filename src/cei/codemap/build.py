"""Codemaps: one flow through the code, step by step, with a diagram.

A codemap starts at one function and follows the calls it makes, in the
order they appear in the code, then the calls those make, and so on:

    1. run_loop_v1.py::main
    2.   src/orchestrator.py::Orchestrator            (created)
    3.   src/orchestrator.py::Orchestrator.run
    4.     src/orchestrator.py::Orchestrator._get_target
    ...

The calls come from the code graph (cei.graph), which resolves direct
calls, self.method(), calls on attributes whose class is known
(self.attacker = Attacker(...); self.attacker.generate()), and calls on
annotated parameters. Calls through dictionaries, callbacks or
dynamically chosen objects are not seen, so a codemap can miss a step.

Where the flow starts:
- a name in the request ("codemap of Orchestrator.run", "... of run_loop_v1.py");
- otherwise, for a request about the whole repository, the entry point
  (script or `if __name__ == "__main__":`) that reaches the most code;
- otherwise the code that best matches the request (by retrieval), preferring
  functions that drive a larger flow.
"""

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from cei.graph.build import CodeGraph

CODEMAP_REQUEST = re.compile(
    r"\b(code[ -]?maps?|call (graph|flow|chain|tree|hierarchy)|"
    r"trace (the |its |this )?(flow|calls?|execution|code path)|execution (flow|path)|control flow|"
    r"walk (me )?through the (code|flow|execution)|flow ?chart of the code)\b", re.I)

# Requests about the repository as a whole: start from its main entry point.
WHOLE_REPO = re.compile(r"\b(repo|repository|project|codebase|code base|whole|overall|entire|main flow|"
                        r"this code|the code)\b", re.I)

STOPWORDS = set("""a an the of for about on in into to from this that these those it its me my you your
can could would will please make create draw build show give generate do does is are be how what
which where when who why with and or as at by up out code codemap codemaps map maps flow flows call
calls graph trace through walk chart execution path control repo repository project codebase base
whole overall entire main run runs""".split())

# Folders whose entry points are scripts around the project rather than the project itself.
SIDE_FOLDERS = re.compile(r"(^|/)(tests?|examples?|docs?|scripts?|benchmarks?|deployment|deploy|"
                          r"experiments?|notebooks?|tools?)(/|$)")


def is_codemap_request(text: str) -> bool:
    return bool(CODEMAP_REQUEST.search(text))


@dataclass
class Step:
    number: int
    node: dict
    depth: int
    parent: int | None = None          # number of the step that calls this one
    call_line: int | None = None       # line of that call
    created: bool = False              # the call creates an instance of a class
    also_calls: list[int] = field(default_factory=list)   # repeated calls to earlier steps
    text: str = ""                     # one-sentence explanation, from the LLM or the docstring

    @property
    def name(self) -> str:
        return self.node["id"].split("::", 1)[-1]

    @property
    def path(self) -> str:
        return self.node["path"]


@dataclass
class Codemap:
    repo: str
    commit: str | None
    title: str
    start: str
    reason: str
    steps: list[Step]
    overview: str = ""
    truncated: bool = False

    def url(self, step: Step) -> str | None:
        if not (self.repo and self.commit):
            return None
        n = step.node
        return (f"https://github.com/{self.repo}/blob/{self.commit}/{quote(n['path'])}"
                f"#L{n['start_line']}-L{n['end_line']}")


# ---------------------------------------------------------------- tracing

def calls_from(graph: CodeGraph, node_id: str) -> list[dict]:
    """Call edges out of a node, in the order the calls appear in the code."""
    edges = [e for e in graph.out.get(node_id, []) if e["kind"] == "calls" and e["target"] in graph.nodes]
    return sorted(edges, key=lambda e: e.get("line") or 0)


def reach(graph: CodeGraph, node_id: str, depth: int = 4) -> int:
    """How many functions and classes a node reaches through calls, within `depth`."""
    seen, frontier = {node_id}, [node_id]
    for _ in range(depth):
        nxt = []
        for n in frontier:
            for e in calls_from(graph, n):
                if e["target"] not in seen and not _is_record(graph, e["target"]):
                    seen.add(e["target"])
                    nxt.append(e["target"])
        frontier = nxt
    return len(seen) - 1


def trace(graph: CodeGraph, start: str, max_depth: int = 4, max_steps: int = 32) -> tuple[list[Step], bool]:
    """Depth-first walk over calls from `start`, in call order.

    Each function appears once; a later call to it is noted on the caller as
    `also_calls`. Constructors are shown but not expanded. Returns the steps
    and whether the step limit cut the walk short."""
    steps: list[Step] = []
    number_of: dict[str, int] = {}
    truncated = False

    def visit(node_id: str, depth: int, parent: Step | None, line: int | None) -> None:
        nonlocal truncated
        if node_id in number_of:
            if parent is not None and number_of[node_id] not in parent.also_calls \
                    and number_of[node_id] != parent.number:
                parent.also_calls.append(number_of[node_id])
            return
        if len(steps) >= max_steps:
            truncated = True
            return
        node = graph.nodes[node_id]
        if node["kind"] == "class" and parent is not None and not _has_methods(graph, node_id):
            return                         # a record type (dataclass, NamedTuple): noise in a flow
        step = Step(len(steps) + 1, node, depth, parent.number if parent else None, line,
                    created=node["kind"] == "class" and parent is not None)
        steps.append(step)
        number_of[node_id] = step.number
        if step.created or depth >= max_depth:
            return
        if node["kind"] == "class":        # the start itself is a class: walk its methods' calls
            for method in sorted((n for n in graph.nodes.values()
                                  if n["id"].startswith(node_id + ".") and n["kind"] == "function"),
                                 key=lambda n: n["start_line"]):
                visit(method["id"], depth + 1, step, method["start_line"])
            return
        for e in calls_from(graph, node_id):
            visit(e["target"], depth + 1, step, e.get("line"))

    visit(start, 0, None, None)
    return steps, truncated


def _is_record(graph: CodeGraph, node_id: str) -> bool:
    return graph.nodes[node_id]["kind"] == "class" and not _has_methods(graph, node_id)


def _has_methods(graph: CodeGraph, class_id: str) -> bool:
    return any(nid.startswith(class_id + ".") for nid in graph.nodes)


# ---------------------------------------------------------------- choosing where to start

def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][\w./-]*", text)


def named_start(graph: CodeGraph, text: str) -> str | None:
    """A function, class or file named in the request.

    Plain English words are not taken as names ("how is an attack scored"
    must not pick a function called attack). A word counts as a name when it
    is in backticks or followed by "()", looks like code (has "_" or ".", or
    is camelCase), is a capitalised class name, or is a .py file."""
    by_name: dict[str, list[str]] = {}
    classes: dict[str, list[str]] = {}
    for nid, n in graph.nodes.items():
        if n["kind"] in ("function", "class"):
            q = nid.split("::", 1)[1]
            by_name.setdefault(q.lower(), []).append(nid)
            short = q.rsplit(".", 1)[-1]
            if short.lower() != q.lower():
                by_name.setdefault(short.lower(), []).append(nid)
            if n["kind"] == "class":
                classes.setdefault(short, []).append(nid)
    explicit = {w.strip("`").removesuffix("()") for w in re.findall(r"`[^`]+`|[A-Za-z_][\w.]*\(\)", text)}
    for word in _words(text):
        w = word.strip("./-`'\"").removesuffix("()")
        if not w or w.lower() in STOPWORDS:
            continue
        if w.endswith(".py"):                               # a file: its entry or busiest function
            files = [p for p in graph.nodes if graph.nodes[p]["kind"] == "module"
                     and (p == w or p.endswith("/" + w))]
            if files:
                return file_start(graph, files[0])
            continue
        found: list[str] = []
        if w in explicit or "_" in w or "." in w or re.search(r"[a-z][A-Z]", w):
            found = by_name.get(w.lower(), [])
            exact = [nid for nid in found if nid.split("::", 1)[1].lower() == w.lower()]
            found = exact or found
        elif w[0].isupper():
            found = classes.get(w, [])
        if found:
            return max(found, key=lambda nid: reach(graph, nid))
    return None


def file_start(graph: CodeGraph, path: str) -> str:
    for ep in graph.data.get("entry_points", []):
        if ep["path"] == path and ep.get("node"):
            return ep["node"]
    symbols = [n for n in graph.symbols_in(path) if n["kind"] in ("function", "class")]
    return max(symbols, key=lambda n: reach(graph, n["id"]))["id"] if symbols else path


def main_entry(graph: CodeGraph) -> tuple[str, str] | None:
    """The entry point that reaches the most code; project entry points before
    deployment, test and example scripts."""
    candidates = {}
    for ep in graph.data.get("entry_points", []):
        node = ep.get("node")
        if node and node in graph.nodes:
            kind = "console script" if ep["kind"] == "script" else "entry point"
            candidates.setdefault(node, (ep["path"], kind))
    if not candidates:
        return None

    def score(node: str):
        path = candidates[node][0]
        return (candidates[node][1] == "console script", not SIDE_FOLDERS.search(path), reach(graph, node))

    best = max(candidates, key=score)
    if reach(graph, best) == 0:
        return None
    path, kind = candidates[best]
    return best, f"the {kind} {path} reaches the most code"


def busiest(graph: CodeGraph) -> str | None:
    funcs = [n["id"] for n in graph.nodes.values() if n["kind"] == "function"]
    return max(funcs, key=lambda nid: reach(graph, nid)) if funcs else None


SUFFIX = re.compile(r"(ings?|ed|ers?|es|s|ions?)$")


def stem(word: str) -> str:
    """Crude stem for matching words against names: scoring, scored,
    scorer -> scor; strategies -> strat; succeeds -> succe."""
    w = word.lower()
    if len(w) > 5 and w.endswith(("ied", "ies")):     # queried, strategies -> query, strategy
        w = w[:-3] + "y"
    elif len(w) > 5:
        w = SUFFIX.sub("", w)
        if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "aeiouls":   # logged -> logg -> log
            w = w[:-1]
    return w[:5]


def _stems(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[A-Za-z]{4,}", topic_of(text))}


def nodes_in_span(graph: CodeGraph, path: str, start: int, end: int) -> list[str]:
    """Classes and functions a chunk covers: the innermost one at its first
    line, that one's class, and those that start inside it."""
    out = []
    at = graph.node_at(path, start) or graph.node_at(path, end)
    if at:
        out.append(at["id"])
        qual = at["id"].split("::", 1)[1]
        if "." in qual and at["id"].rsplit(".", 1)[0] in graph.nodes:
            out.append(at["id"].rsplit(".", 1)[0])
    for n in graph.symbols_in(path):
        if start <= n["start_line"] <= end and n["id"] not in out:
            out.append(n["id"])
    return out


def retrieved_start(graph: CodeGraph, hits, request: str = "") -> tuple[str, str] | None:
    """Best start among the retrieved code.

    Relevance (search rank) times a bonus for driving a flow (capped, so a
    huge loop does not beat the function the question is about) times a
    bonus for sharing words with the request ("scored" -> score()). Classes
    without methods and functions that call nothing are only used if
    nothing else was found."""
    stems = _stems(request)
    best, best_score, fallback = None, 0.0, None
    for rank, hit in enumerate(hits):
        m = hit.chunk["metadata"]
        if m.get("kind") == "summary" or m.get("start_line") is None:
            continue
        options = nodes_in_span(graph, m["path"], m["start_line"], m.get("end_line") or m["start_line"])
        if not options:
            continue
        side = 0.5 if SIDE_FOLDERS.search(m["path"]) else 1.0     # experiments/, tests/, ...
        for nid in options:
            fallback = fallback or nid
            r = reach(graph, nid)
            if r == 0 or nid.rsplit(".", 1)[-1].startswith("__"):    # constructors set up, they are no flow
                continue
            name = nid.lower()            # file path and qualified name: "pipeline" matches ..._pipeline.py
            shared = sum(1 for st in stems if st in name)
            flow = 1 + math.log2(1 + min(r, 8)) / math.log2(9)          # 1.3 (one call) .. 2 (8 or more)
            score = side / math.sqrt(1 + rank) * flow * (1 + shared)
            if score > best_score:
                best, best_score = nid, score
    if best is None and fallback is None:
        return None
    return best or fallback, "it is the code that best matches the request and drives a flow"


def codemap_query(text: str) -> str:
    """The request without the codemap words, for searching the code."""
    return re.sub(r"\s+", " ", CODEMAP_REQUEST.sub(" ", text)).strip() or text


def topic_of(text: str) -> str:
    """What is left of a codemap request after the codemap words."""
    rest = CODEMAP_REQUEST.sub(" ", text)
    return " ".join(w for w in _words(rest) if w.lower() not in STOPWORDS)


def choose_start(graph: CodeGraph, request: str, hits=None, start: str | None = None) -> tuple[str, str]:
    """(node id, why) for where the codemap starts."""
    if start:
        nid = start if start in graph.nodes else named_start(graph, start)
        if not nid:
            raise ValueError(f"No function, class or file called {start!r} in the code graph.")
        return nid, f"you asked to start at {start}"
    nid = named_start(graph, request)
    if nid:
        return nid, "it is named in the request"
    topic = topic_of(request)
    if (not topic or WHOLE_REPO.search(request) and len(topic.split()) <= 1) and main_entry(graph):
        return main_entry(graph)
    if callable(hits):                # retrieval is only run when it is needed
        hits = hits()
    if hits:
        found = retrieved_start(graph, hits, request)
        if found:
            return found
    found = main_entry(graph)
    if found:
        return found
    nid = busiest(graph)
    if nid is None:
        raise ValueError("The code graph has no Python functions to map.")
    return nid, "it is the function that reaches the most code"


def build_codemap(graph: CodeGraph, request: str = "", hits=None, start: str | None = None,
                  max_depth: int = 4, max_steps: int = 32) -> Codemap:
    node, reason = choose_start(graph, request, hits, start)
    steps, truncated = trace(graph, node, max_depth, max_steps)
    for step in steps:
        step.text = step.node.get("doc") or ""
    name = node.split("::", 1)[-1]
    return Codemap(graph.data.get("repo") or "", graph.data.get("commit"),
                   f"Codemap: {name}", node, reason, steps, truncated=truncated)


# ---------------------------------------------------------------- source code for the explanation

def load_sources(repo_dir: Path) -> dict[str, str]:
    path = repo_dir / "documents.jsonl"
    sources = {}
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["metadata"].get("language") == "python":
                    sources[d["metadata"]["path"]] = d["text"]
    return sources


def step_code(step: Step, sources: dict[str, str], max_lines: int = 60) -> str:
    text = sources.get(step.path)
    if not text:
        return step.node.get("signature", "")
    lines = text.splitlines()[step.node["start_line"] - 1:step.node["end_line"]]
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"    ... ({len(lines) - max_lines} more lines)"]
    return "\n".join(lines)


# ---------------------------------------------------------------- output

def _location(step: Step) -> str:
    n = step.node
    return f"{n['path']}:{n['start_line']}-{n['end_line']}"


def to_mermaid(cm: Codemap) -> str:
    """Flowchart of the steps, grouped by file; edge labels are the call order."""
    lines = ["flowchart TD"]
    files: dict[str, list[Step]] = {}
    for s in cm.steps:
        files.setdefault(s.path, []).append(s)
    for i, (path, steps) in enumerate(files.items()):
        lines.append(f'  subgraph file{i}["{_mermaid_text(path)}"]')
        for s in steps:
            label = f"{s.number}. {s.name}" + (" (new)" if s.created else "")
            lines.append(f'    s{s.number}["{_mermaid_text(label)}"]')
        lines.append("  end")
    order: dict[int, int] = {}
    for s in cm.steps:
        if s.parent is not None:
            order[s.parent] = order.get(s.parent, 0) + 1
            lines.append(f"  s{s.parent} -->|{order[s.parent]}| s{s.number}")
    for s in cm.steps:
        for target in s.also_calls:
            lines.append(f"  s{s.number} -.-> s{target}")
    return "\n".join(lines)


def _mermaid_text(text: str) -> str:
    return text.replace('"', "#quot;").replace("<", "#lt;").replace(">", "#gt;")


def to_markdown(cm: Codemap) -> str:
    out = [f"# {cm.title}", "", f"Repository: {cm.repo}" + (f" at {cm.commit[:10]}" if cm.commit else ""),
           "", f"Starts at `{cm.start.split('::', 1)[-1]}` in `{cm.steps[0].path}`, because {cm.reason}.", ""]
    if cm.overview:
        out += [cm.overview, ""]
    out += ["```mermaid", to_mermaid(cm), "```", "", "## Steps", ""]
    for s in cm.steps:
        indent = "  " * s.depth
        url = cm.url(s)
        where = f"[{_location(s)}]({url})" if url else _location(s)
        verb = "creates " if s.created else ""
        called = f", called at line {s.call_line}" if s.call_line and s.parent else ""
        out.append(f"{indent}{s.number}. {verb}`{s.name}` — {where}{called}")
        if s.text:
            out.append(f"{indent}   {s.text}")
        if s.also_calls:
            out.append(f"{indent}   Also calls step {', '.join(map(str, s.also_calls))} again.")
    out += ["", _limits(cm)]
    return "\n".join(out)


def _limits(cm: Codemap) -> str:
    note = ("Calls are read from the code without running it: calls through dictionaries, "
            "callbacks or objects chosen at run time are not shown.")
    if cm.truncated:
        note += f" The map stops after {len(cm.steps)} steps; ask for a codemap of a later step to go deeper."
    return note


def to_text(cm: Codemap) -> str:
    """Plain text for the console chat."""
    out = [cm.title, f"Starts at {cm.start.split('::', 1)[-1]} ({cm.steps[0].path}), because {cm.reason}.", ""]
    if cm.overview:
        out += [cm.overview, ""]
    for s in cm.steps:
        indent = "  " * s.depth
        verb = "creates " if s.created else ""
        out.append(f"{indent}{s.number}. {verb}{s.name}  [{_location(s)}]")
        if s.text:
            out.append(f"{indent}   {s.text}")
        if s.also_calls:
            out.append(f"{indent}   (also calls step {', '.join(map(str, s.also_calls))} again)")
    out += ["", _limits(cm)]
    return "\n".join(out)


# A soft palette for files; the same file always gets the same colour in one map.
PALETTE = ["#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3", "#ede9fe", "#ccfbf1", "#ffedd5", "#e0e7ff",
           "#f3f4f6", "#fae8ff"]
BORDER = ["#3b82f6", "#16a34a", "#d97706", "#db2777", "#7c3aed", "#0d9488", "#ea580c", "#4f46e5",
          "#6b7280", "#c026d3"]


def to_svg(cm: Codemap, row: int = 34, indent: int = 26, box_width: int = 330) -> str:
    """Call tree drawn as indented boxes with elbow connectors, coloured by
    file; each box links to its code on GitHub. Needs no JavaScript."""
    files = list(dict.fromkeys(s.path for s in cm.steps))
    colour = {f: i % len(PALETTE) for i, f in enumerate(files)}
    max_depth = max(s.depth for s in cm.steps)
    width = max_depth * indent + box_width + 300
    legend_h = 22 * ((len(files) + 1) // 2) + 10
    height = len(cm.steps) * row + 16 + legend_h
    y_of = {s.number: 8 + (s.number - 1) * row for s in cm.steps}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">']
    # connectors first, so boxes sit on top
    for s in cm.steps:
        if s.parent is None:
            continue
        p = next(x for x in cm.steps if x.number == s.parent)
        x0 = 8 + p.depth * indent + 10
        y0 = y_of[p.number] + row - 8
        y1 = y_of[s.number] + (row - 8) / 2
        x1 = 8 + s.depth * indent
        parts.append(f'<path d="M{x0},{y0} V{y1} H{x1}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>')
    for s in cm.steps:
        x, y = 8 + s.depth * indent, y_of[s.number]
        c = colour[s.path]
        label = f"{s.number}. {'new ' if s.created else ''}{s.name}"
        if len(label) > 44:
            label = label[:43] + "…"
        url = cm.url(s)
        box = (f'<rect x="{x}" y="{y}" width="{box_width}" height="{row - 8}" rx="5" fill="{PALETTE[c]}" '
               f'stroke="{BORDER[c]}" stroke-width="1"{" stroke-dasharray=\"4 3\"" if s.created else ""}/>'
               f'<text x="{x + 8}" y="{y + (row - 8) / 2 + 4}" fill="#111827" font-weight="600">'
               f'{html.escape(label)}</text>'
               f'<text x="{x + box_width + 8}" y="{y + (row - 8) / 2 + 4}" fill="#4b5563">'
               f'{html.escape(_location(s))}'
               f'{html.escape("   (also calls step " + ", ".join(map(str, s.also_calls)) + ")") if s.also_calls else ""}</text>')
        title = f"<title>{html.escape(s.node.get('signature') or s.name)}</title>"
        parts.append(f'<a href="{html.escape(url, quote=True)}" target="_blank">{title}{box}</a>' if url
                     else f"<g>{title}{box}</g>")
    ly = len(cm.steps) * row + 16
    for i, f in enumerate(files):
        x = 8 + (i % 2) * (width // 2)
        y = ly + (i // 2) * 22
        c = colour[f]
        parts.append(f'<rect x="{x}" y="{y}" width="14" height="14" rx="3" fill="{PALETTE[c]}" stroke="{BORDER[c]}"/>'
                     f'<text x="{x + 20}" y="{y + 11}" fill="#374151">{html.escape(f)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def to_html(cm: Codemap, standalone: bool = True) -> str:
    """The diagram and the steps. standalone=False gives a fragment for a notebook."""
    def esc(t):
        return html.escape(t)
    items = []
    for s in cm.steps:
        url = cm.url(s)
        name = f"<code>{esc(s.name)}</code>"
        name = f'<a href="{esc(url)}" target="_blank">{name}</a>' if url else name
        extra = f" <span style='color:#6b7280'>(also calls step {', '.join(map(str, s.also_calls))})</span>" \
            if s.also_calls else ""
        text = f"<div style='color:#374151'>{esc(s.text)}</div>" if s.text else ""
        items.append(f"<li value='{s.number}' style='margin:4px 0 4px {s.depth * 18}px'>"
                     f"{'creates ' if s.created else ''}{name} "
                     f"<span style='color:#6b7280'>{esc(_location(s))}</span>{extra}{text}</li>")
    body = (f"<h3 style='margin:4px 0'>{esc(cm.title)}</h3>"
            f"<p style='margin:4px 0;color:#374151'>Starts at <code>{esc(cm.start.split('::', 1)[-1])}</code> "
            f"in <code>{esc(cm.steps[0].path)}</code>, because {esc(cm.reason)}.</p>"
            + (f"<p style='margin:6px 0'>{esc(cm.overview)}</p>" if cm.overview else "")
            + f"<div style='overflow-x:auto;margin:8px 0'>{to_svg(cm)}</div>"
            + f"<ol style='padding-left:22px'>{''.join(items)}</ol>"
            + f"<p style='color:#6b7280;font-size:0.85em'>{esc(_limits(cm))}</p>")
    if not standalone:
        return body
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{esc(cm.title)} — {esc(cm.repo)}</title></head>"
            "<body style='font-family:ui-sans-serif,system-ui,sans-serif;max-width:1200px;margin:24px auto;"
            f"padding:0 16px'>{body}</body></html>")


def save(cm: Codemap, folder: Path) -> tuple[Path, Path]:
    """Write <name>.md (Mermaid diagram, renders on GitHub) and <name>.html."""
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", cm.start.split("::", 1)[-1]).strip("_") or "codemap"
    md, page = folder / f"{slug}.md", folder / f"{slug}.html"
    md.write_text(to_markdown(cm), encoding="utf-8")
    page.write_text(to_html(cm), encoding="utf-8")
    return md, page
