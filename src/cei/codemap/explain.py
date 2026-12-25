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
1. <step 1 name>: <one sentence: what it does in this flow>
2. <step 2 name>: <one sentence>
...

Write exactly one line per step, for every step in the list, in order, each \
starting with the step's number and name as given. Do not merge or skip \
steps. Say what each step does for the flow (for example "picks the target \
model", "scores the reply"), based on its code; do not just repeat its name."""


def explain_prompt(cm: Codemap, sources: dict[str, str], max_chars: int = 16000) -> str:
    head = [f"Repository: {cm.repo}", f"Flow starting at {cm.start.split('::', 1)[-1]}", "",
            f"The {len(cm.steps)} steps to explain:"]
    head += [f"{s.number}. {s.name}" for s in cm.steps]
    head += ["", "The code of each step:", ""]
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
# "name: text", "name() - text", "name in path/file.py (calls it from step 3): text"
NAMED = re.compile(r"^(?:new\s+)?([\w.]+)(?:\(\))?(?:\s+in\s+\S+)?(?:\s*\([^)]*\))?\s*[:\-\u2013\u2014]\s*(.+)$")


def _matches(step, name: str) -> bool:
    name = name.lower().removeprefix("new ").strip()
    full = step.name.lower()
    return name == full or name == full.rsplit(".", 1)[-1] or full.endswith("." + name)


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
            in_overview = False
            step = numbers[int(m.group(1))]
            # The line must name its step: a model that merges or skips steps
            # would otherwise put sentences on the wrong ones.
            named = NAMED.match(re.sub(r"[*`]", "", m.group(2)).strip())   # **name**: / `name` -
            if not named or not _matches(step, named.group(1)):
                continue
            step.text = named.group(2).strip()
            done += 1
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
