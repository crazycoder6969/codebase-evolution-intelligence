"""Send each question to the kind of context that can answer it.

broad     "what is this repo for?", "how is it organised?", "where do I start?"
          -> the repository summary first, then folder and file summaries and
             documentation (README sections, docs/*.md)
flow      "how does scoring work end to end?", "what happens when an attack
          succeeds?", "which parts use the strategy library?"
          -> a path through the code graph (see cei.retrieve.flow): an outline
             of the calls, then the code of the steps that match best
specific  "where is the signature checked?", "what does load_config do?"
          -> code chunks, then: the rest of a class or function that was split
             over several chunks, the graph neighbours of the best hits (what
             they call, inherit from, or are called by), and the summaries of
             their files

Questions about size ("how many files/lines/bytes?") and about what the
project uses ("which models are used?") also go the broad way: the repo
summary lists sizes and the values in config files. Short follow-ups such as
"can you estimate it?" keep the route of the question they follow (see
follow_up_route).

Both routes rank data files (large JSON, JSONL, CSV: experiment results,
datasets) lower unless the question asks about results or data, and drop
chunks whose text repeats one already taken (copied files).

Questions are classified with simple rules (classify()); anything not
clearly broad is treated as specific, which is the old behaviour. Repos
analysed before summaries existed still work: the router falls back to
plain similarity search when there is nothing better.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from cei.embed.base import Embedder
from cei.graph.build import CodeGraph
from cei.summarize.cards import CODE_LANGUAGES
from cei.summarize.structured import is_data_file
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
    # size of the whole thing
    r"how (many|much) (files|lines|bytes|code|folders|modules|classes|functions|kb|mb|space|disk)|"
    r"how (big|large|long) is|(file|disk|total|repo|repository|project|codebase) size|size of (this|the|it)|"
    r"lines of code|"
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


# "Which models / libraries / datasets are used?": answered by config files
# and the repo summary rather than by any one piece of code.
INVENTORY = re.compile(
    r"\b(which|what)( are| is| kinds? of| types? of)?( the)?( different| main| all)? "
    r"(models?|llms?|language models|libraries|dependencies|packages|frameworks|languages|datasets|"
    r"tools|apis|providers|backends|services|config(uration)?s?|settings)\b",
    re.IGNORECASE)
# Which "Values of '<key>'" lines in config summaries answer an inventory question.
INVENTORY_KEYS = [
    (re.compile(r"models?|llms?|language models", re.I),
     ("model", "models", "model_name", "model_id", "llm", "embedding_model")),
    (re.compile(r"datasets?", re.I), ("dataset", "datasets")),
    (re.compile(r"providers?|backends?|apis?|services?", re.I), ("provider", "backend", "base_url", "engine")),
    (re.compile(r"libraries|dependencies|packages|frameworks", re.I), ("package", "dependencies")),
]


def inventory_keys(question: str) -> tuple[str, ...]:
    m = INVENTORY.search(question)
    if not m:
        return ()
    noun = m.group(5)
    for pattern, keys in INVENTORY_KEYS:
        if pattern.fullmatch(noun):
            return keys
    return ()


# Questions that are about results or data: data files are not ranked down for these.
ABOUT_DATA = re.compile(
    r"\b(results?|data|dataset|json|jsonl|csv|scores?|asr|metrics?|accuracy|numbers?|logs?|outputs?|"
    r"success rate|benchmark|table|statistics|stats)\b", re.IGNORECASE)
# Words that point back at the previous question.
BACK_REFERENCE = re.compile(
    r"^(and|but|so|also|then|why|how come|what about|how about|can you|could you|would you|please)\b|"
    r"\b(it|its|that|this|those|these|them|they|there|one|ones|though|else|again|more)\b",
    re.IGNORECASE)


def _code_hints(question: str) -> list[str]:
    return [m.group(0) for m in CODE_HINT.finditer(question) if m.group(0) not in NOT_CODE]


def classify(question: str) -> str:
    """'broad' for questions about the repository as a whole, 'flow' for how
    parts of the code connect (end to end, what happens after, who uses it),
    else 'specific'."""
    from cei.retrieve.flow import flow_direction
    hinted = bool(_code_hints(question))
    if not hinted and (BROAD.search(question) or INVENTORY.search(question)):
        return "broad"
    if flow_direction(question):
        return "flow"
    return "specific"


def is_follow_up(question: str) -> bool:
    """A short question that leans on the previous one ("can you estimate it?")."""
    words = re.findall(r"[\w']+", question)
    return len(words) <= 8 and not _code_hints(question) and bool(BACK_REFERENCE.search(question))


def follow_up_route(question: str, previous_route: str | None) -> str:
    """The route for a chat question: a short follow-up keeps the previous
    question's route, anything else is classified on its own."""
    if previous_route and is_follow_up(question) and not BROAD.search(question):
        return previous_route
    return classify(question)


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
            return m.get("file_kind") != "data"
        if m.get("level") == "file":
            return m.get("source_language") in CODE_LANGUAGES + DOC_LANGUAGES
        return False                       # the repo summary is pinned separately
    return m.get("language") in DOC_LANGUAGES or m.get("path") == "__overview__"


def is_config_summary(c: dict) -> bool:
    m = _meta(c)
    return is_summary(c) and m.get("level") == "file" and m.get("file_kind") == "config" \
        and not NOT_OVERVIEW.search(m.get("path", ""))


class Router:
    def __init__(self, index: SimpleIndex, embedder: Embedder, graphs: dict[str, CodeGraph] | None = None,
                 neighbours: int = 2, file_summaries: int = 2, per_file: int = 2,
                 min_relative_score: float = 0.6, data_penalty: float = 0.1):
        self.index = index
        # subtracted from the similarity of data-file chunks (results, datasets)
        self.data_penalty = data_penalty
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

        # file length per path, to tell big JSON data files from small config files
        lengths: dict[tuple[str, str], int] = {}
        for (repo, path), spans in self.spans.items():
            lengths[(repo, path)] = max(end for _, end, _ in spans)
        self.is_data = np.array([
            (not is_summary(c) and is_data_file(_meta(c).get("path", ""), _meta(c).get("language", ""),
                                                lengths.get((_meta(c).get("repo"), _meta(c).get("path")), 0)))
            or (is_summary(c) and _meta(c).get("file_kind") == "data")
            for c in index.chunks], dtype=bool)
        # chunks with the same text (copied files) are only taken once
        self.body_hash = [hashlib.sha1(c["text"].split("\n\n", 1)[-1].encode()).hexdigest()
                          for c in index.chunks]
        self.code = index.mask("code", lambda c: not is_summary(c))
        self.summaries = index.mask("summary", is_summary)
        self.repo_summaries = index.mask("repo-summary", lambda c: _meta(c).get("level") == "repo")
        self.broad_pool = index.mask("broad-pool", in_broad_pool)
        self.config_pool = self.broad_pool | index.mask("config-summary", is_config_summary)

    # ------------------------------------------------------------------ public

    def retrieve(self, question: str, k: int = 6, query: str | None = None,
                 route: str | None = None) -> list[Hit]:
        """`query` is what gets embedded (e.g. the question plus the previous
        one in a chat); `question` decides the route unless `route` is given."""
        if not self.index.chunks:
            return []
        qv = self.embedder.embed_query(query or question)
        penalize = not ABOUT_DATA.search(question)
        route = route or classify(question)
        if route == "broad" and self.summaries.any():
            return self.broad(qv, k, config=bool(INVENTORY.search(question)), penalize=penalize,
                              keys=inventory_keys(question))
        if route == "flow" and self.graphs:
            from cei.retrieve.flow import flow_hits
            hits = flow_hits(self, question, qv, k, penalize)
            if hits:
                return hits
        return self.specific(qv, k, penalize=penalize)

    def broad(self, qv: np.ndarray, k: int, config: bool = False, penalize: bool = True,
              keys: tuple[str, ...] = ()) -> list[Hit]:
        pinned = [self._hit(i, qv, "repo summary") for i in np.flatnonzero(self.repo_summaries)]
        pinned = sorted(pinned, key=lambda h: -h.score)[:2]
        if keys:
            # "Which models are used?": the config files that list models, most values first
            listing = []
            for i in np.flatnonzero(self.config_pool & ~self.repo_summaries):
                c = self.index.chunks[i]
                if not is_config_summary(c):
                    continue
                n = sum(len(line.split(": ", 1)[-1].split(", ")) for line in c["text"].splitlines()
                        if any(line.startswith(f"Values of '{key}' ") for key in keys))
                if n:
                    listing.append((n, i))
            pinned += [self._hit(i, qv, "config summary") for _, i in sorted(listing, reverse=True)[:2]]
        pool = self.config_pool if config else self.broad_pool
        hits = self._diverse(self._search(qv, k * 3, pool, penalize), max(1, k - len(pinned)))
        return pinned + hits

    def specific(self, qv: np.ndarray, k: int, penalize: bool = True) -> list[Hit]:
        hits = self._search(qv, k, self.code, penalize)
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

    def _search(self, qv: np.ndarray, k: int, only: np.ndarray, penalize: bool = True) -> list[Hit]:
        """Top k within `only`, data files ranked down, repeated text skipped.
        Hits keep their real similarity as score."""
        if not only.any():
            return []
        scores = self.index.vectors @ qv
        ranked = scores - self.data_penalty * self.is_data if penalize else scores
        ranked = np.where(only, ranked, -np.inf)
        out: list[Hit] = []
        seen: set[str] = set()
        for i in np.argsort(-ranked):
            if not np.isfinite(ranked[i]) or len(out) == k:
                break
            if self.body_hash[i] in seen:
                continue
            seen.add(self.body_hash[i])
            out.append(Hit(float(scores[i]), self.index.chunks[i]))
        return out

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
             query: str | None = None, routed: bool = True, route: str | None = None) -> list[Hit]:
    """Routed retrieval (the default), or plain top-k similarity with routed=False.
    The Router is built once per index and kept on it."""
    if not routed:
        from cei.retrieve.simple import search
        return search(query or question, embedder, index, k)
    router = getattr(index, "_router", None)
    if router is None or router.embedder is not embedder:
        router = Router(index, embedder)
        index._router = router
    return router.retrieve(question, k, query=query, route=route)
