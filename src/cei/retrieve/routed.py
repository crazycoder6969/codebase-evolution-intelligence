"""Send each question to the kind of context that can answer it.

broad     "what is this repo for?", "how is it organised?", "where do I start?"
          -> the repository summary first, then folder and file summaries and
             documentation (README sections, docs/*.md)
specific  "where is the signature checked?", "what does load_config do?"
          -> code chunks, then: the rest of a class or function that was split
             over several chunks, the graph neighbours of the best hits (what
             they call, inherit from, or are called by), and the summaries of
             their files

Questions are classified with simple rules (classify()); anything not
clearly broad is treated as specific, which is the old behaviour. Repos
analysed before summaries existed still work: the router falls back to
plain similarity search when there is nothing better.
"""

from __future__ import annotations

import re

import numpy as np

from cei.embed.base import Embedder
from cei.graph.build import CodeGraph
from cei.summarize.cards import CODE_LANGUAGES
from cei.retrieve.simple import Hit, SimpleIndex

_WHOLE = (r"(repo|repository|project|codebase|code ?base|library|package|tool|app|application|"
          r"framework|system)")
BROAD = re.compile(
    # words that only make sense about the whole thing
    r"\b(overview|architecture|architectural|high[- ]level|big picture|layout|walk ?through|tour|"
    r"getting started|entry ?points?|"
    r"organi[sz](ed|ation)|structured?|"
    r"main (components?|parts?|modules?|pieces|features|ideas?|concepts?)|"
    r"key (components?|parts?|modules?|features|concepts?)|"
    r"where (do|should|can) i (start|begin)|"
    # questions that name the whole repository
    rf"(purpose|goal|summary|structure) of (this|the)( whole| entire)? {_WHOLE}|"
    rf"summar(ise|ize) (this|the)( whole| entire)? {_WHOLE}|"
    r"(give|write) (me )?an? (short |brief |quick )?summary|"
    rf"what('?s| is| does| are) (this|the|it)( \w+)? {_WHOLE}\b|"
    r"what('?s| is) (this|it) (for|about)|"
    rf"(explain|describe) (this|the)( whole| entire)? {_WHOLE}|"
    rf"how (is|does) (this|the) {_WHOLE}\b|"
    r"how (do|can|should) i (use|run|install|set ?up|build|deploy) (this|it|the (project|code|experiments?|"
    r"app|application|tool|library|package|repo|repository|benchmarks?))"
    r")\b",
    re.IGNORECASE)

# Signs that the question names something in the code.
CODE_HINT = re.compile(
    r"`|\(\)|\b\w+\.(py|js|ts|tsx|jsx|go|rs|java|rb|cpp|c|h|md|json|ya?ml|toml)\b|\b[a-z]+_[a-z0-9_]+\b|"
    r"\b[A-Za-z]+[a-z0-9][A-Z]\w*\b|\bline \d+")
NOT_CODE = {"GitHub", "GitLab", "JavaScript", "TypeScript", "PyTorch", "NumPy", "OpenAI", "FastAPI",
            "YouTube", "LinkedIn", "PostgreSQL", "MySQL", "MongoDB", "macOS", "iOS", "DeepWiki"}


def classify(question: str) -> str:
    """'broad' for questions about the repository as a whole, else 'specific'."""
    hints = [m.group(0) for m in CODE_HINT.finditer(question) if m.group(0) not in NOT_CODE]
    return "broad" if BROAD.search(question) and not hints else "specific"


def _meta(chunk: dict) -> dict:
    return chunk["metadata"]


def is_summary(c: dict) -> bool:
    return _meta(c).get("kind") == "summary"


DOC_LANGUAGES = ("markdown", "rst")
NOT_OVERVIEW = re.compile(r"(^|/)(LICEN[CS]E|COPYING|CODE_OF_CONDUCT|SECURITY|CHANGES|CHANGELOG|HISTORY)"
                          r"([.-][\w.]*)?$", re.IGNORECASE)


def in_broad_pool(c: dict) -> bool:
    """What broad questions draw on besides the repo summary: folder summaries,
    summaries of code and documentation files, documentation chunks and the
    overview. Config files, licences and changelogs are left out: they are
    short and generic, so they match vague questions without answering them."""
    m = _meta(c)
    if NOT_OVERVIEW.search(m.get("path", "")):
        return False
    if is_summary(c):
        if m.get("level") == "folder":
            return True
        if m.get("level") == "file":
            return m.get("source_language") in CODE_LANGUAGES + DOC_LANGUAGES
        return False                       # the repo summary is pinned separately
    return m.get("language") in DOC_LANGUAGES or m.get("path") == "__overview__"


class Router:
    def __init__(self, index: SimpleIndex, embedder: Embedder, graphs: dict[str, CodeGraph] | None = None,
                 neighbours: int = 2, file_summaries: int = 2, per_file: int = 2,
                 min_relative_score: float = 0.6):
        self.index = index
        self.embedder = embedder
        self.neighbours = neighbours
        # extras scoring below this share of the best hit's score are left out
        self.min_relative_score = min_relative_score
        self.file_summaries = file_summaries
        self.per_file = per_file
        if graphs is None:
            graphs = {}
            for repo, repo_dir in index.repo_dirs.items():
                g = CodeGraph.load(repo_dir)
                if g:
                    graphs[repo] = g
        self.graphs = graphs
        self.position = {c["id"]: i for i, c in enumerate(index.chunks)}
        # (repo, path) -> [(start, end, position)] of code chunks, to map graph nodes to chunks
        self.spans: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
        # (repo, path, symbol) -> positions, for classes/functions split over several chunks
        self.parts: dict[tuple[str, str, str], list[int]] = {}
        for i, c in enumerate(index.chunks):
            m = _meta(c)
            if not is_summary(c) and m.get("start_line"):
                self.spans.setdefault((m["repo"], m["path"]), []).append((m["start_line"], m["end_line"], i))
                symbol = m.get("symbol")
                if symbol and symbol not in ("module-level", "repo overview"):
                    self.parts.setdefault((m["repo"], m["path"], symbol), []).append(i)

        self.code = index.mask("code", lambda c: not is_summary(c))
        self.summaries = index.mask("summary", is_summary)
        self.repo_summaries = index.mask("repo-summary", lambda c: _meta(c).get("level") == "repo")
        self.broad_pool = index.mask("broad-pool", in_broad_pool)

    # ------------------------------------------------------------------ public

    def retrieve(self, question: str, k: int = 6, query: str | None = None) -> list[Hit]:
        """`query` is what gets embedded (e.g. the question plus the previous
        one in a chat); `question` alone decides the route."""
        if not self.index.chunks:
            return []
        qv = self.embedder.embed_query(query or question)
        if classify(question) == "broad" and self.summaries.any():
            return self.broad(qv, k)
        return self.specific(qv, k)

    def broad(self, qv: np.ndarray, k: int) -> list[Hit]:
        pinned = [self._hit(i, qv, "repo summary") for i in np.flatnonzero(self.repo_summaries)]
        pinned = sorted(pinned, key=lambda h: -h.score)[:2]
        hits = self._diverse(self.index.search(qv, k * 3, only=self.broad_pool), max(1, k - len(pinned)))
        return pinned + hits

    def specific(self, qv: np.ndarray, k: int) -> list[Hit]:
        hits = self.index.search(qv, k, only=self.code)
        if not hits:
            return []
        seen = {h.chunk["id"] for h in hits}
        floor = hits[0].score * self.min_relative_score
        extras: list[Hit] = []

        for hit in hits[:2]:
            m = _meta(hit.chunk)
            parts = self.parts.get((m.get("repo"), m.get("path"), m.get("symbol")), [])
            rest = [self._hit(p, qv, f"rest of {m['symbol']}") for p in parts
                    if self.index.chunks[p]["id"] not in seen]
            if rest:
                best = max(rest, key=lambda h: h.score)
                seen.add(best.chunk["id"])
                extras.append(best)

        added = 0
        for hit in hits[:2]:
            for pos in self._neighbour_chunks(hit):
                if added >= self.neighbours:
                    break
                cand = self._hit(pos, qv, f"graph neighbour of {_meta(hit.chunk)['path']}")
                if cand.chunk["id"] not in seen and cand.score >= floor:
                    seen.add(cand.chunk["id"])
                    extras.append(cand)
                    added += 1

        added = 0
        for hit in hits[:3]:
            m = _meta(hit.chunk)
            pos = self.position.get(f"{m['repo']}:summary:file:{m['path']}")
            if pos is not None and self.index.chunks[pos]["id"] not in seen and added < self.file_summaries:
                seen.add(self.index.chunks[pos]["id"])
                extras.append(self._hit(pos, qv, "file summary"))
                added += 1
        return hits + extras

    # ------------------------------------------------------------------ helpers

    def _hit(self, pos: int, qv: np.ndarray, note: str = "") -> Hit:
        return Hit(float(self.index.vectors[pos] @ qv), self.index.chunks[pos], note)

    def _diverse(self, hits: list[Hit], k: int) -> list[Hit]:
        """At most `per_file` hits from one file, so one long README does not fill the list."""
        out, per = [], {}
        for h in hits:
            p = _meta(h.chunk)["path"]
            if per.get(p, 0) < self.per_file:
                per[p] = per.get(p, 0) + 1
                out.append(h)
            if len(out) == k:
                break
        return out

    def _neighbour_chunks(self, hit: Hit) -> list[int]:
        """Chunks holding the functions/classes that the code in `hit` calls or
        inherits from, then the ones that call it."""
        m = _meta(hit.chunk)
        graph = self.graphs.get(m.get("repo"))
        if not graph or not m.get("start_line"):
            return []
        start, end = m["start_line"], m["end_line"]
        inside = [n["id"] for n in graph.symbols_in(m["path"]) if start <= n["start_line"] <= end]
        if not inside:
            node = graph.node_at(m["path"], start)
            inside = [node["id"]] if node else []
        result: list[int] = []
        for nid in inside:
            for other in graph.neighbours(nid):
                node = graph.nodes[other]
                if node["path"] == m["path"] and start <= node["start_line"] <= end:
                    continue  # already in this chunk
                pos = self._chunk_at(m["repo"], node["path"], node["start_line"])
                if pos is not None and pos not in result:
                    result.append(pos)
        return result

    def _chunk_at(self, repo: str, path: str, line: int) -> int | None:
        best = None
        for start, end, pos in self.spans.get((repo, path), []):
            if start <= line <= end and (best is None or end - start < best[1] - best[0]):
                best = (start, end, pos)
        return best[2] if best else None


def retrieve(question: str, embedder: Embedder, index: SimpleIndex, k: int = 6,
             query: str | None = None, routed: bool = True) -> list[Hit]:
    """Routed retrieval (the default), or plain top-k similarity with routed=False.
    The Router is built once per index and kept on it."""
    if not routed:
        from cei.retrieve.simple import search
        return search(query or question, embedder, index, k)
    router = getattr(index, "_router", None)
    if router is None or router.embedder is not embedder:
        router = Router(index, embedder)
        index._router = router
    return router.retrieve(question, k, query=query)
