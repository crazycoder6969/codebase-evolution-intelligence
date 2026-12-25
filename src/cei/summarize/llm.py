"""Optional LLM-written summaries, added on top of the cards.

Bottom-up: each code file is summarized from its card plus its code, each
folder from its card (which now lists the file summaries), and the repo from
its card (which now lists the folder summaries). Every summary is cached by a
hash of the exact prompt and model, so a re-run only calls the model for
files whose text, card or neighbours changed.

This costs one model call per code file, plus one per folder and one for the
repo: minutes for a mid-sized repo on a GPU, much longer on a laptop CPU.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from cei.generate.base import LLM
from cei.graph.build import CodeGraph
from cei.summarize.cards import CODE_LANGUAGES, build_cards

SYSTEM = ("You write short, accurate summaries of source code for developers who are new "
          "to a repository. Use only the facts given. Never invent features, files or names. "
          "Plain prose, no headings, no bullet lists unless asked.")

FILE_PROMPT = """Summarize this file from the repository {repo} in 2-4 sentences: what it is for, \
its main classes or functions, and how it fits with the rest of the repository (what uses it, \
what it uses).

{card}

Code (may be cut off):
```{language}
{code}
```"""

FOLDER_PROMPT = """Summarize this folder of the repository {repo} in 2-3 sentences: what the code \
in it is responsible for, and how it relates to the rest of the repository.

{card}"""

REPO_PROMPT = """Explain what the repository {repo} is for and how it is organised, for someone \
seeing it for the first time. Write one paragraph of 4-6 sentences: its purpose, its main \
components and what each does, how data or control flows between them, and where to start \
reading. Then stop.

{card}"""


class SummaryCache:
    """{sha256(model + prompt): summary} in summary_cache.json. Only entries
    used by the latest run are kept when saving."""

    def __init__(self, path: Path):
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self.model: str | None = data.get("model")
        self.entries: dict[str, str] = data.get("entries", {})
        self.used: dict[str, str] = {}
        self.new_calls = 0

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\0{SYSTEM}\0{prompt}".encode()).hexdigest()

    def summary(self, prompt: str, llm: LLM | None, model: str | None) -> str | None:
        """Cached summary, or a new one from `llm`. Without an llm, cache only."""
        name = llm.name if llm else model
        if not name:
            return None
        k = self.key(name, prompt)
        if k not in self.entries:
            if llm is None:
                return None
            text = llm.chat([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}]).strip()
            self.entries[k] = text
            self.new_calls += 1
        self.used[k] = self.entries[k]
        return self.entries[k]

    def save(self, model: str | None) -> None:
        if self.used:
            self.path.write_text(json.dumps({"model": model, "entries": self.used}, indent=1),
                                 encoding="utf-8")


def _first_sentence(text: str, limit: int = 200) -> str:
    text = " ".join(text.split())
    end = text.find(". ")
    text = text[:end + 1] if 0 < end < limit else text
    return text if len(text) <= limit else text[:limit - 3] + "..."


def llm_summaries(documents: list[dict], graph: CodeGraph | None, cache: SummaryCache,
                  llm: LLM | None = None, max_code_chars: int = 6000,
                  progress: Callable[[str], None] | None = None, stats: dict | None = None
                  ) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Returns (summaries by "level:path", file notes, folder notes).

    With llm=None only cached summaries are returned (no model calls), so a
    re-analysis without --llm keeps the summaries made earlier."""
    model = llm.name if llm else cache.model
    repo = documents[0]["metadata"].get("repo", "") if documents else ""
    by_path = {d["metadata"]["path"]: d for d in documents}
    out: dict[str, str] = {}

    # 1. files
    file_notes: dict[str, str] = {}
    file_cards = [c for c in build_cards(documents, graph)
                  if c.level == "file" and c.language in CODE_LANGUAGES]
    for i, card in enumerate(file_cards, 1):
        if progress and llm:
            progress(f"Summarizing files with {model}: {i}/{len(file_cards)} ({card.path})")
        code = by_path[card.path]["text"][:max_code_chars]
        prompt = FILE_PROMPT.format(repo=repo, card=card.text, language=card.language, code=code)
        text = cache.summary(prompt, llm, model)
        if text:
            out[f"file:{card.path}"] = text
            file_notes[card.path] = _first_sentence(text)

    # 2. folders, from cards that list the file summaries
    folder_notes: dict[str, str] = {}
    folder_cards = [c for c in build_cards(documents, graph, file_notes) if c.level == "folder"]
    for i, card in enumerate(folder_cards, 1):
        if progress and llm:
            progress(f"Summarizing folders: {i}/{len(folder_cards)} ({card.path}/)")
        text = cache.summary(FOLDER_PROMPT.format(repo=repo, card=card.text), llm, model)
        if text:
            out[f"folder:{card.path}"] = text
            folder_notes[card.path] = _first_sentence(text)

    # 3. the repository, from a card that lists the folder summaries
    if progress and llm:
        progress("Summarizing the repository")
    repo_card = next(c for c in build_cards(documents, graph, file_notes, folder_notes, stats)
                     if c.level == "repo")
    text = cache.summary(REPO_PROMPT.format(repo=repo, card=repo_card.text), llm, model)
    if text:
        out["repo:__repo__"] = text
    return out, file_notes, folder_notes
