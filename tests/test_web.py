"""Tests for the dashboard backend, with fake models (no downloads, no Ollama)."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # needed by FastAPI's TestClient

from fastapi.testclient import TestClient

from cei.embed.run import embed_repo
from cei.generate.base import LLM
from cei.web.app import create_app
from tests.test_embed import TEXTS, FakeEmbedder, write_chunks


class StreamingFakeLLM(LLM):
    def __init__(self, name, num_ctx):
        self.name = name

    def chat(self, messages, on_token=None):
        for piece in ["Splits by ", "heading [1]."]:
            on_token(piece)
        return "Splits by heading [1]."


@pytest.fixture
def client(tmp_path):
    write_chunks(tmp_path / "o__r", TEXTS)
    embed_repo(tmp_path / "o__r", FakeEmbedder())
    app = create_app(tmp_path, ollama_host="http://127.0.0.1:9",
                     embedder_factory=lambda key: FakeEmbedder(),
                     llm_factory=StreamingFakeLLM, model_keys=["fake"])
    return TestClient(app)


def test_page_and_static_files_are_served(client):
    assert "Codebase Evolution Intelligence" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_status_reports_ollama_down(client):
    s = client.get("/api/status").json()
    assert s["ollama"]["ok"] is False and s["ollama"]["models"] == []


def test_repos_lists_indexed_repo(client):
    repos = client.get("/api/repos").json()
    assert repos == [{"repo": "o/r", "url": None, "commit": "", "branch": None,
                      "chunks": 3, "models": ["fake"]}]


def test_ingest_rejects_non_github_url(client):
    r = client.post("/api/ingest", json={"url": "https://example.com/x", "model": "fake"})
    assert r.status_code == 400 and "GitHub" in r.json()["detail"]


def test_ask_streams_sources_then_tokens(client):
    r = client.post("/api/ask", json={"question": "markdown heading", "model": "fake", "llm": "x", "k": 2})
    events = [json.loads(line) for line in r.text.splitlines()]
    assert events[0]["type"] == "sources"
    assert events[0]["sources"][0]["path"] == "f1.py"
    assert events[0]["sources"][0]["text"] == "split markdown by heading"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Splits by heading [1]."
    assert events[-1] == {"type": "done"}


def test_ask_without_embeddings_explains(client):
    r = client.post("/api/ask", json={"question": "q", "model": "fake", "repo": "nobody/else"})
    assert r.status_code == 400 and "Add the repo" in r.json()["detail"]
