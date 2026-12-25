"""Explain a codemap's steps in plain words with the local LLM.

One request: the steps with their code go in, and the model answers with an
overview and one sentence per step. Steps it skips keep their docstring."""

from __future__ import annotations

import re

from cei.codemap.build import Codemap, step_code
from cei.generate.base import LLM, TokenHandler

SYSTEM = """You explain how code works, for a developer new to the repository. \
You are given one flow through the code as numbered steps: each step is a \
function or class, indented under the step that calls it, with its code. \
Answer in exactly this format and nothing else:

Overview: <2-3 sentences: what this flow does from start to end>
1. <one sentence: what step 1 does in this flow>
2. <one sentence for step 2>
...

Write one line for every step number, in order. Say what each step does for \
the flow (for example "picks the target model", "scores the reply"), based \
on its code; do not just repeat its name. Do not invent steps."""


def explain_prompt(cm: Codemap, sources: dict[str, str], max_chars: int = 16000) -> str:
    head = [f"Repository: {cm.repo}", f"Flow starting at {cm.start.split('::', 1)[-1]}", ""]
    per_step = max(300, max_chars // max(1, len(cm.steps)))
    body = []
    for s in cm.steps:
        indent = "  " * s.depth
        what = "creates an instance of class" if s.created else "calls"
        caller = f" ({what} it from step {s.parent})" if s.parent else " (start)"
        code = step_code(s, sources, max_lines=40 if not s.created else 15)
        if len(code) > per_step:
            code = code[:per_step] + "\n    ..."
        body.append(f"{indent}Step {s.number}: {s.name} in {s.path}{caller}\n```python\n{code}\n```")
    return "\n".join(head + body)


STEP_LINE = re.compile(r"^\s*(?:step\s*)?(\d+)[.):]\s*(.+)$", re.I)


def apply_explanation(cm: Codemap, text: str) -> int:
    """Put the model's overview and step sentences into the codemap.
    Returns how many steps got a sentence."""
    numbers = {s.number: s for s in cm.steps}
    done = 0
    overview: list[str] = []
    in_overview = False
    for line in text.splitlines():
        line = line.strip().strip("*").strip()
        m = STEP_LINE.match(line)
        if m and int(m.group(1)) in numbers:
            numbers[int(m.group(1))].text = m.group(2).strip().strip("*").strip()
            done += 1
            in_overview = False
        elif line.lower().startswith("overview:"):
            overview = [line.split(":", 1)[1].strip()]
            in_overview = True
        elif in_overview and line:
            overview.append(line)
    if overview:
        cm.overview = " ".join(overview).strip()
    return done


def explain(cm: Codemap, sources: dict[str, str], llm: LLM, on_token: TokenHandler | None = None) -> int:
    num_ctx = getattr(llm, "num_ctx", 8192)
    max_chars = int(num_ctx * 3 * 0.6)       # roughly 3 characters a token; leave room for the answer
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": explain_prompt(cm, sources, max_chars)}]
    return apply_explanation(cm, llm.chat(messages, on_token=on_token))
