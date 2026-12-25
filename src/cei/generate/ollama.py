"""Local LLMs served by Ollama (https://ollama.com), free and private.

Talks to Ollama's HTTP API with the standard library only, so no extra
Python packages are needed. Ollama itself must be installed and running:

    ollama serve                  # usually started automatically by the app
    ollama pull qwen2.5-coder:7b  # download a model once
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from cei.generate.base import LLM, Message, TokenHandler

DEFAULT_MODEL = "qwen2.5-coder:7b"
DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    pass


def resolve_host(host: str | None = None) -> str:
    """Use the given host, else $OLLAMA_HOST, else localhost:11434."""
    host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/").replace("://0.0.0.0", "://localhost")


def list_models(host: str | None = None, timeout: float = 5) -> list[str]:
    """Names of the models already downloaded in Ollama (`ollama list`)."""
    url = f"{resolve_host(host)}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise OllamaError(f"Could not reach Ollama at {resolve_host(host)}: {e}") from None
    return sorted(m["name"] for m in data.get("models", []))


class OllamaLLM(LLM):
    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None,
                 num_ctx: int = 8192, temperature: float = 0.1, timeout: float = 600,
                 max_tokens: int = 1500, repeat_penalty: float = 1.15):
        self.name = model
        self.host = resolve_host(host)
        # Ollama's default context window is small (2048-4096 tokens depending
        # on version) and longer prompts are cut off WITHOUT an error, so the
        # window is always set explicitly. Bigger windows use more memory.
        self.num_ctx = num_ctx
        self.temperature = temperature
        # Small models sometimes repeat a list forever; a cap on the answer
        # length and a repeat penalty keep that from filling the context.
        self.max_tokens = max_tokens
        self.repeat_penalty = repeat_penalty
        self.timeout = timeout

    def chat(self, messages: list[Message], on_token: TokenHandler | None = None) -> str:
        body = json.dumps({
            "model": self.name,
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature,
                        "num_predict": self.max_tokens, "repeat_penalty": self.repeat_penalty},
        }).encode()
        request = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
        parts: list[str] = []
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                # The reply streams back as one JSON object per line.
                for line in response:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise OllamaError(f"Ollama error: {event['error']}")
                    piece = event.get("message", {}).get("content", "")
                    if piece:
                        parts.append(piece)
                        if on_token:
                            on_token(piece)
                    if event.get("done"):
                        break
        except urllib.error.HTTPError as e:
            raise OllamaError(self._explain_http_error(e)) from None
        except urllib.error.URLError as e:
            raise OllamaError(
                f"Could not reach Ollama at {self.host} ({e.reason}). Is it running? "
                f"Start it with `ollama serve` or open the Ollama app."
            ) from None
        return "".join(parts)

    def _explain_http_error(self, e: urllib.error.HTTPError) -> str:
        try:
            detail = json.loads(e.read()).get("error", "")
        except (ValueError, OSError):
            detail = ""
        if e.code == 404 and "not found" in detail:
            return f"Model {self.name!r} is not downloaded. Run: ollama pull {self.name}"
        return f"Ollama returned HTTP {e.code}: {detail or e.reason}"
