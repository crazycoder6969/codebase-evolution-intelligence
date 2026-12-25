"""Tests for the generation stage: prompt building, the Ollama client (against
a fake local Ollama server) and the full ask pipeline. No downloads needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cei.embed.run import embed_repo
from cei.generate.ask import answer_question
from cei.generate.base import LLM
from cei.generate.ollama import OllamaError, OllamaLLM, resolve_host
from cei.generate.prompt import build_context, build_messages, context_budget
from cei.retrieve.simple import Hit, SimpleIndex
from tests.test_embed import TEXTS, FakeEmbedder, write_chunks


def hit(path, body, score=0.9, start=1, end=10, symbol=None):
    return Hit(score, {"text": f"Repository: o/r\nFile: {path}\n\n{body}",
                       "metadata": {"repo": "o/r", "path": path, "language": "python",
                                    "start_line": start, "end_line": end, "symbol": symbol}})


# ---------------------------------------------------------------- prompt

def test_build_context_numbers_sources_and_strips_header():
    text, used = build_context([hit("a.py", "def a(): pass", symbol="def a"), hit("b.py", "x = 1")], 10_000)
    assert len(used) == 2
    assert "[1] o/r a.py:1-10 (def a)" in text and "[2] o/r b.py:1-10" in text
    assert "Repository:" not in text and "```python\ndef a(): pass\n```" in text


def test_build_context_respects_budget_but_keeps_one_source():
    hits = [hit("a.py", "a" * 500), hit("b.py", "b" * 500)]
    _, used = build_context(hits, 700)
    assert [h.chunk["metadata"]["path"] for h in used] == ["a.py"]

    text, used = build_context([hit("big.py", "x" * 5000)], 1000)
    assert len(used) == 1 and "(truncated)" in text and len(text) < 1100


def test_build_messages_shape():
    messages, _ = build_messages("what does a do?", [hit("a.py", "def a(): pass")], 5000)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "Question: what does a do?" in messages[1]["content"]
    assert messages[1]["content"].rstrip().endswith("supports.")


def test_context_budget_grows_with_window():
    assert context_budget(16384) > context_budget(8192) > context_budget(4096)


# ---------------------------------------------------------------- Ollama client

class FakeOllama(BaseHTTPRequestHandler):
    """Mimics POST /api/chat: streams the reply as JSON lines."""
    requests: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        if body["model"] != "good-model":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"model '{body['model']}' not found"}).encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for piece in ["Hello", ", ", "world [1]"]:
            self.wfile.write(json.dumps({"message": {"role": "assistant", "content": piece},
                                         "done": False}).encode() + b"\n")
        self.wfile.write(json.dumps({"message": {"role": "assistant", "content": ""},
                                     "done": True}).encode() + b"\n")

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama_url():
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeOllama.requests = []
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_ollama_streams_reply_and_sends_context_window(ollama_url):
    llm = OllamaLLM("good-model", host=ollama_url, num_ctx=4096)
    pieces = []
    reply = llm.chat([{"role": "user", "content": "hi"}], on_token=pieces.append)
    assert reply == "Hello, world [1]" and pieces == ["Hello", ", ", "world [1]"]
    sent = FakeOllama.requests[0]
    assert sent["stream"] is True and sent["options"]["num_ctx"] == 4096
    assert sent["options"]["num_predict"] == 1500 and sent["options"]["repeat_penalty"] > 1


def test_ollama_missing_model_says_how_to_pull(ollama_url):
    with pytest.raises(OllamaError, match="ollama pull missing-model"):
        OllamaLLM("missing-model", host=ollama_url).chat([{"role": "user", "content": "hi"}])


def test_ollama_not_running_says_how_to_start():
    with pytest.raises(OllamaError, match="ollama serve"):
        OllamaLLM("good-model", host="http://127.0.0.1:9", timeout=2).chat(
            [{"role": "user", "content": "hi"}])


def test_resolve_host(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert resolve_host() == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:1234")
    assert resolve_host() == "http://localhost:1234"
    assert resolve_host("https://example.com/") == "https://example.com"


# ---------------------------------------------------------------- full pipeline

class RecordingLLM(LLM):
    name = "recording"

    def __init__(self):
        self.messages = None

    def chat(self, messages, on_token=None):
        self.messages = messages
        return "It splits by heading [1]."


def test_answer_question_end_to_end(tmp_path):
    write_chunks(tmp_path / "o__r", TEXTS)
    embedder = FakeEmbedder()
    embed_repo(tmp_path / "o__r", embedder)
    llm = RecordingLLM()

    result = answer_question("markdown heading", embedder, SimpleIndex.load(tmp_path, "fake"), llm, k=2)
    assert result.text == "It splits by heading [1]."
    assert result.sources[0].chunk["metadata"]["path"] == "f1.py"   # best match is source [1]
    assert "[1] o/r f1.py" in llm.messages[1]["content"]


def test_answer_question_with_empty_index(tmp_path):
    result = answer_question("anything", FakeEmbedder(), SimpleIndex.load(tmp_path, "fake"), RecordingLLM())
    assert result.sources == [] and "cei-ingest" in result.text
