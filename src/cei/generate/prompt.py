"""Turn a question plus retrieved chunks into messages for the LLM.

Each chunk becomes a numbered source labelled with its file and lines, so
the model can cite [1], [2], ... and the user can check the answer.
"""

from __future__ import annotations

from urllib.parse import quote

from cei.generate.base import Message
from cei.retrieve.simple import Hit

SYSTEM_PROMPT = """\
You answer questions about a code repository using only the numbered sources \
provided, which are excerpts retrieved from that repository.

- Base every statement on the sources. Cite them inline like [1] or [2][3].
- Refer to code by file path and function or class name.
- When asked which or how many things there are (models, files, settings, \
...), list every one the sources mention, not only the first few.
- If the sources do not contain the answer, say so plainly and mention which \
sources came closest. Do not guess or use outside knowledge about this code.
- Be concise. Use short code snippets only when they help."""


def source_label(hit: Hit) -> str:
    m = hit.chunk["metadata"]
    if m.get("kind") == "flow":
        return f"{m['repo']} code flow ({m.get('direction', '')}) from {m['symbol']} in {m['path']}"
    if m.get("kind") == "summary":
        what = "repository summary" if m.get("level") == "repo" else f"{m['path']} ({m['level']} summary)"
        return f"{m['repo']} {what}"
    where = m["path"] if m.get("start_line") is None else f"{m['path']}:{m['start_line']}-{m['end_line']}"
    symbol = f" ({m['symbol']})" if m.get("symbol") else ""
    return f"{m['repo']} {where}{symbol}"


def source_url(hit: Hit) -> str | None:
    """Permanent GitHub link to the cited lines, pinned to the ingested commit."""
    m = hit.chunk["metadata"]
    base, commit, path = m.get("url"), m.get("commit"), m.get("path")
    if not (base and commit and path):
        return None
    if path.startswith("__"):            # repo overview or repo summary
        return f"{base}/tree/{commit}"
    if m.get("level") == "folder":
        return f"{base}/tree/{commit}/{quote(path)}"
    anchor = f"#L{m['start_line']}-L{m['end_line']}" if m.get("start_line") else ""
    return f"{base}/blob/{commit}/{quote(path)}{anchor}"


def chunk_body(hit: Hit) -> str:
    # Drop the "Repository/File/Section" header added at ingestion; the
    # source label already carries that information.
    return hit.chunk["text"].split("\n\n", 1)[-1]


def build_context(hits: list[Hit], max_chars: int) -> tuple[str, list[Hit]]:
    """Format hits as numbered sources, best first, until max_chars is used.
    Returns the text and the hits actually included (always at least one,
    shortened if it alone is too long)."""
    blocks: list[str] = []
    used: list[Hit] = []
    total = 0
    for hit in hits:
        lang = hit.chunk["metadata"].get("language", "")
        block = f"[{len(used) + 1}] {source_label(hit)}\n```{lang}\n{chunk_body(hit)}\n```"
        if used and total + len(block) > max_chars:
            break
        if not used and len(block) > max_chars:
            block = block[:max_chars] + "\n...(truncated)\n```"
        blocks.append(block)
        used.append(hit)
        total += len(block)
    return "\n\n".join(blocks), used


def build_messages(question: str, hits: list[Hit], max_context_chars: int) -> tuple[list[Message], list[Hit]]:
    context, used = build_context(hits, max_context_chars)
    # The rule is repeated after the question: small local models follow
    # instructions much more reliably when they come last.
    user = (f"Sources:\n\n{context}\n\nQuestion: {question}\n\n"
            "Answer using only the sources above, and cite the source number in "
            "square brackets, like [1], after each statement it supports.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}], used


def context_budget(num_ctx: int, reserve_tokens: int = 1500, chars_per_token: float = 3.0) -> int:
    """Characters of sources that fit in the model's context window, leaving
    room for the instructions, the question and the answer. Code averages
    roughly 3-4 characters per token; 3 is the cautious end."""
    return max(2000, int((num_ctx - reserve_tokens) * chars_per_token))
