"""The common interface every LLM implements.

Anything that turns a conversation into a reply (a local Ollama model, a
hosted API, a fake used in tests) subclasses `LLM`. The rest of the pipeline
only talks to this interface, so models can be swapped with one setting.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

#: A message in the usual chat format: {"role": "system"|"user"|"assistant", "content": "..."}
Message = dict[str, str]
#: Called with each piece of text as it is generated (for printing live).
TokenHandler = Callable[[str], None]


class LLM(ABC):
    #: Human-readable model name, e.g. "qwen2.5-coder:7b".
    name: str

    @abstractmethod
    def chat(self, messages: list[Message], on_token: TokenHandler | None = None) -> str:
        """Return the full reply. If `on_token` is given, call it with each
        piece of the reply as it arrives."""
