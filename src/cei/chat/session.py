"""Chat about one repository, with memory of the conversation so far.

The model itself remembers nothing between requests, so every question is
sent together with the recent questions and answers of the same chat:

    system prompt
    user: earlier question 1        } recent turns, oldest first, trimmed
    assistant: earlier answer 1     } to fit the context window
    ...
    user: sources for THIS question + the question

Follow-ups like "why?" or "show me the tests for that" carry little meaning
on their own, so retrieval also searches with the previous question
attached, and keeps the best chunks from both searches.

Retrieval is routed (cei.retrieve.routed): questions about the repository as
a whole get its summaries and docs, specific ones get code plus graph
neighbours.
"""

from __future__ import annotations

import contextlib
import io
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from cei.codemap.build import build_codemap, codemap_query, is_codemap_request, load_sources, save as save_codemap, to_html, to_text
from cei.embed.base import Embedder
from cei.embed.models import DEFAULT_MODEL as DEFAULT_EMBED_MODEL, get_embedder
from cei.embed.run import embed_repo
from cei.generate.ask import Answer
from cei.generate.base import LLM, Message, TokenHandler
from cei.generate.ollama import DEFAULT_MODEL as DEFAULT_LLM, OllamaLLM
from cei.graph.build import GRAPH_VERSION, CodeGraph
from cei.generate.prompt import SYSTEM_PROMPT, build_messages, context_budget, source_label, source_url
from cei.ingest.github_to_rag import Settings, parse_github_url, process_repo
from cei.retrieve.routed import BACK_REFERENCE, follow_up_route, is_follow_up, retrieve
from cei.retrieve.simple import Hit, SimpleIndex

CHAT_NOTE = """

This is a conversation. Earlier questions and answers are included so you \
can follow up on them. Use them for context, but base new statements on the \
sources in the latest message, and cite only those sources."""

# "[1]" or "[2][3]" not attached to a name, so code like items[1] is left alone.
CITATION_RE = re.compile(r"(?<![\w\])])\[\d+\](?:\[\d+\])*")


def strip_citations(text: str) -> str:
    """Remove citation markers from prose, leaving fenced code blocks untouched."""
    parts = text.split("```")
    for i in range(0, len(parts), 2):  # even parts are outside code fences
        prose = CITATION_RE.sub("", parts[i])
        prose = re.sub(r"[ \t]+(?=[.,;:!?])", "", prose)   # "heading [1]." -> "heading."
        parts[i] = re.sub(r"(?<=\S)[ \t]{2,}", " ", prose)  # keeps leading indentation
    return "```".join(parts)

#: Called with short status messages while a repository is being prepared.
Progress = Callable[[str], None]


@dataclass
class Turn:
    question: str
    answer: str
    sources: list[Hit] = field(default_factory=list)
    route: str = ""      # "broad" or "specific", as the router chose


class ChatSession:
    """One conversation about one repository."""

    def __init__(self, repo: str, embedder: Embedder, index: SimpleIndex, llm: LLM,
                 k: int = 6, num_ctx: int = 8192, history_turns: int = 4,
                 history_share: float = 0.3, answer_chars_kept: int = 1500, routed: bool = True,
                 repo_dir: Path | None = None):
        self.repo = repo
        self.embedder = embedder
        self.index = index
        self.llm = llm
        self.k = k
        self.num_ctx = num_ctx
        self.history_turns = history_turns
        # At most this share of the prompt budget goes to earlier turns; the
        # rest is left for this question's sources.
        self.history_share = history_share
        self.answer_chars_kept = answer_chars_kept
        self.routed = routed
        self.repo_dir = repo_dir or index.repo_dirs.get(repo)
        self.turns: list[Turn] = []
        self.started_at = datetime.now()

    # ------------------------------------------------------------- retrieval

    def retrieve(self, question: str) -> list[Hit]:
        previous = self.turns[-1] if self.turns else None
        route = follow_up_route(question, previous.route if previous else None)
        self._route = route
        if previous is None:
            return retrieve(question, self.embedder, self.index, self.k, routed=self.routed, route=route)
        both = f"{previous.question}\n{question}"
        if is_follow_up(question):
            # "Can you estimate it?" means little on its own: search with the
            # previous question attached, on the previous question's route.
            return retrieve(question, self.embedder, self.index, self.k, routed=self.routed,
                            route=route, query=both)
        hits = retrieve(question, self.embedder, self.index, self.k, routed=self.routed, route=route)
        if not BACK_REFERENCE.search(question):
            return hits          # a new, self-contained question: the old topic would only add noise
        # It may refer back ("why does it fail there?"): also search with the
        # previous question attached, and keep the best of both.
        follow = retrieve(question, self.embedder, self.index, self.k, routed=self.routed,
                          route=route, query=both)
        # a code flow is ordered along the calls: merging would scatter it
        for found in (hits, follow):
            if found and found[0].chunk["metadata"].get("kind") == "flow":
                return found
        best: dict[str, Hit] = {}
        for hit in hits + follow:
            cid = hit.chunk["id"]
            if cid not in best or hit.score > best[cid].score:
                best[cid] = hit
        # Hits with a note were added by the router (repo summary, graph
        # neighbours, file summaries): keep the repo summary first and the
        # others after the best matches.
        pins = ("repo summary", "config summary")
        pinned = [h for h in best.values() if h.note in pins]
        main = sorted((h for h in best.values() if not h.note), key=lambda h: h.score, reverse=True)
        extra = [h for h in best.values() if h.note and h.note not in pins]
        return pinned + main[:self.k - len(pinned) if pinned else self.k] + extra[:4]

    # ------------------------------------------------------------- prompt

    def history_messages(self, max_chars: int) -> list[Message]:
        """Recent turns as chat messages, oldest first, within max_chars.
        Citation numbers are removed: they pointed at that turn's sources,
        which are not sent again."""
        messages: list[Message] = []
        used = 0
        for turn in reversed(self.turns[-self.history_turns:]):
            answer = strip_citations(turn.answer).strip()
            if len(answer) > self.answer_chars_kept:
                answer = answer[:self.answer_chars_kept] + " ..."
            size = len(turn.question) + len(answer)
            if used + size > max_chars:
                break
            messages[:0] = [{"role": "user", "content": turn.question},
                            {"role": "assistant", "content": answer}]
            used += size
        return messages

    def build(self, question: str, hits: list[Hit]) -> tuple[list[Message], list[Hit]]:
        budget = context_budget(self.num_ctx)
        history = self.history_messages(int(budget * self.history_share))
        history_chars = sum(len(m["content"]) for m in history)
        messages, used = build_messages(question, hits, max(2000, budget - history_chars))
        system = {"role": "system", "content": SYSTEM_PROMPT + CHAT_NOTE}
        return [system, *history, messages[-1]], used

    # ------------------------------------------------------------- chat

    def ask(self, question: str, on_token: TokenHandler | None = None) -> Answer:
        question = question.strip()
        if is_codemap_request(question):
            return self.codemap(question, on_token)
        hits = self.retrieve(question)
        if not hits:
            return Answer(f"Nothing is indexed for {self.repo}. Open the chat again to ingest it.", [])
        messages, used = self.build(question, hits)
        text = self.llm.chat(messages, on_token=on_token)
        self.turns.append(Turn(question, text, used, getattr(self, "_route", "")))
        return Answer(text, used)

    def codemap(self, question: str, on_token: TokenHandler | None = None) -> Answer:
        """Map one flow through the code (cei.codemap) instead of answering from
        retrieved chunks: the steps come from the code graph, and the model
        explains each step from its code."""
        graph = CodeGraph.load(self.repo_dir) if self.repo_dir else None
        if graph is None:
            return Answer(f"There is no code graph for {self.repo}, so I can't map its code. "
                          "Open the chat again to rebuild it.", [])

        def hits():
            return retrieve(codemap_query(question), self.embedder, self.index, 8, routed=self.routed,
                            route="specific")
        try:
            cm = build_codemap(graph, question, hits)
        except ValueError as e:
            return Answer(str(e), [])
        if on_token:
            on_token(f"Mapping {len(cm.steps)} steps from {cm.start.split('::', 1)[-1]}; "
                     "explaining each step ...\n\n")
        from cei.codemap.explain import explain
        explain(cm, load_sources(self.repo_dir), self.llm, on_token=on_token)
        files = list(save_codemap(cm, self.repo_dir / "codemaps"))
        text = to_text(cm) + f"\n\nSaved {files[0]} (Mermaid diagram) and {files[1]} (open in a browser)."
        self.turns.append(Turn(question, to_text(cm), [], "specific"))
        return Answer(text, [], html=to_html(cm, standalone=False), files=files)

    def transcript(self) -> str:
        lines = [f"# Chat about {self.repo}", "",
                 f"Started {self.started_at:%Y-%m-%d %H:%M}, model {getattr(self.llm, 'name', '?')}", ""]
        for n, turn in enumerate(self.turns, 1):
            lines += [f"## {n}. {turn.question}", "", turn.answer, ""]
            if turn.sources:
                lines.append("Sources:")
                for i, h in enumerate(turn.sources, 1):
                    url = source_url(h)
                    lines.append(f"- [{i}] [{source_label(h)}]({url})" if url else f"- [{i}] {source_label(h)}")
                lines.append("")
        return "\n".join(lines)

    def save(self, folder: Path) -> Path | None:
        """Write the transcript as Markdown. Returns None for an empty chat."""
        if not self.turns:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.repo.replace('/', '__')}-{self.started_at:%Y%m%d-%H%M%S}.md"
        path.write_text(self.transcript(), encoding="utf-8")
        return path


class RepoChat:
    """Loads the embedding model and the LLM once, and opens chats on repositories.

    Opening a chat on a repository that is not ingested yet clones, chunks and
    embeds it first. Later chats on the same repository start immediately.
    """

    def __init__(self, data_dir: str | Path = "rag_data", embed_model: str = DEFAULT_EMBED_MODEL,
                 llm_model: str = DEFAULT_LLM, num_ctx: int = 8192, k: int = 6,
                 device: str | None = None, ollama_host: str | None = None,
                 chunker: str = "builtin", embedder: Embedder | None = None,
                 llm: LLM | None = None):
        self.data_dir = Path(data_dir)
        self.embed_model = embed_model
        self.num_ctx = num_ctx
        self.k = k
        self.device = device
        self.chunker = chunker
        self._embedder = embedder
        self.llm = llm or OllamaLLM(llm_model, host=ollama_host, num_ctx=num_ctx)

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:  # loaded on first use: it takes a while
            self._embedder = get_embedder(self.embed_model, device=self.device)
        return self._embedder

    @property
    def chats_dir(self) -> Path:
        return self.data_dir / "chats"

    def _chunker(self, progress: Progress) -> str:
        if self.chunker == "omnichunk":
            try:
                import omnichunk  # noqa: F401
            except ImportError:
                progress('omnichunk is not installed, using the built-in chunker '
                         '(pip install "omnichunk>=2.3" to use it)')
                return "builtin"
        return self.chunker

    def prepare(self, repo_url: str, progress: Progress = print, reingest: bool = False) -> str:
        """Make sure the repository is ingested and embedded. Returns "owner/repo"."""
        owner, name, _ = parse_github_url(repo_url)  # ValueError for a bad URL
        repo = f"{owner}/{name}"
        repo_dir = self.data_dir / f"{owner}__{name}"

        if reingest or not (repo_dir / "chunks.jsonl").is_file():
            progress(f"Cloning and chunking {repo} ...")
            settings = Settings(chunker=self._chunker(progress))
            with contextlib.redirect_stdout(io.StringIO()):  # keep process_repo's log out of the chat
                result = process_repo(repo_url, self.data_dir, settings)
            if result.get("status") != "ok":
                raise RuntimeError(result.get("error") or f"Could not ingest {repo}")
        elif (repo_dir / "documents.jsonl").is_file() and not self._analysis_current(repo_dir):
            # Ingested before summaries existed, or with an older code graph: rebuild them.
            progress(f"Building the code graph and summaries for {repo} ...")
            from cei.summarize.run import analyze_repo
            analyze_repo(repo_dir)

        progress(f"Loading embedding model {self.embed_model} ...")
        embedder = self.embedder

        def on_progress(done: int, total: int) -> None:
            progress(f"Embedding chunks: {done}/{total}")

        stats = embed_repo(repo_dir, embedder, progress=on_progress)
        progress(f"{repo} is ready: {stats['chunks']} chunks "
                 f"({stats['embedded']} embedded now, {stats['reused']} reused)")
        return repo

    @staticmethod
    def _analysis_current(repo_dir: Path) -> bool:
        graph = CodeGraph.load(repo_dir)
        return ((repo_dir / "summaries.jsonl").is_file() and graph is not None
                and graph.data.get("version") == GRAPH_VERSION)

    def open(self, repo_url: str, progress: Progress = print, reingest: bool = False) -> ChatSession:
        repo = self.prepare(repo_url, progress, reingest)
        index = SimpleIndex.load(self.data_dir, self.embedder.key, repo)
        return ChatSession(repo, self.embedder, index, self.llm, k=self.k, num_ctx=self.num_ctx)
