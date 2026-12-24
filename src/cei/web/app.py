"""cei-web: a local dashboard to add GitHub repos and chat with the RAG.

Backend (FastAPI) plus a single static page, served together on localhost:

    GET  /                 the dashboard page
    GET  /api/status       Ollama reachability, available models, defaults
    GET  /api/repos        indexed repos and which embedding models they have
    POST /api/ingest       {url, model} -> start a background ingest + embed job
    GET  /api/jobs         job progress
    POST /api/ask          {question, repo, model, llm, k} -> streamed answer

Usage:
  pip install -e ".[embed,web]"
  cei-web                       # then open http://127.0.0.1:8000
  cei-web --data rag_data --port 8000
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
from pathlib import Path
from typing import Callable, Iterable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cei.embed.base import Embedder
from cei.embed.models import DEFAULT_MODEL as DEFAULT_EMBED_MODEL, MODELS, get_embedder
from cei.embed.run import find_repo_dirs
from cei.generate.base import LLM
from cei.generate.ollama import DEFAULT_MODEL as DEFAULT_LLM, OllamaError, OllamaLLM, list_models, resolve_host
from cei.generate.prompt import build_messages, chunk_body, context_budget, source_label, source_url
from cei.retrieve.routed import retrieve
from cei.retrieve.simple import SimpleIndex
from cei.web.jobs import JobRunner

STATIC_DIR = Path(__file__).parent / "static"


class IngestRequest(BaseModel):
    url: str
    model: str = DEFAULT_EMBED_MODEL


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    repo: str | None = None          # "owner/repo", or None for all repos
    model: str = DEFAULT_EMBED_MODEL  # embedding model
    llm: str = DEFAULT_LLM
    k: int = Field(default=6, ge=1, le=20)
    num_ctx: int = Field(default=8192, ge=2048, le=131072)


def repo_summary(repo_dir: Path) -> dict | None:
    chunks_file = repo_dir / "chunks.jsonl"
    with open(chunks_file, encoding="utf-8") as f:
        first = f.readline()
        count = 1 + sum(1 for line in f if line.strip()) if first.strip() else 0
    if not first.strip():
        return None
    meta = json.loads(first)["metadata"]
    emb_root = repo_dir / "embeddings"
    models = sorted(p.name for p in emb_root.iterdir() if (p / "info.json").is_file()) if emb_root.is_dir() else []
    return {"repo": meta["repo"], "url": meta.get("url"), "commit": meta.get("commit", "")[:10],
            "branch": meta.get("branch"), "chunks": count, "models": models}


def create_app(data_dir: Path = Path("rag_data"), ollama_host: str | None = None,
               embedder_factory: Callable[[str], Embedder] = get_embedder,
               llm_factory: Callable[..., LLM] | None = None,
               model_keys: Iterable[str] | None = None) -> FastAPI:
    """Build the app. The factories exist so tests can pass fake models."""
    data_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="Codebase Evolution Intelligence")
    allowed_models = set(model_keys or MODELS)
    make_llm = llm_factory or (lambda name, num_ctx: OllamaLLM(name, host=ollama_host, num_ctx=num_ctx))

    # Embedding models are slow to load, so each is loaded once and reused.
    embedders: dict[str, Embedder] = {}
    embed_lock = threading.Lock()

    def embedder_for(key: str) -> Embedder:
        if key not in allowed_models:
            raise HTTPException(400, f"Unknown embedding model {key!r}")
        with embed_lock:
            if key not in embedders:
                embedders[key] = embedder_factory(key)
            return embedders[key]

    jobs = JobRunner(data_dir, embedder_for)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def status() -> dict:
        try:
            ollama = {"ok": True, "models": list_models(ollama_host)}
        except OllamaError as e:
            ollama = {"ok": False, "models": [], "error": str(e)}
        return {
            "ollama": {**ollama, "host": resolve_host(ollama_host)},
            "embed_models": [{"key": s.key, "model_id": s.model_id, "size": s.size, "summary": s.summary}
                             for s in MODELS.values()],
            "default_embed_model": DEFAULT_EMBED_MODEL,
            "default_llm": DEFAULT_LLM,
            "data_dir": str(data_dir.resolve()),
        }

    @app.get("/api/repos")
    def repos() -> list[dict]:
        return [s for d in find_repo_dirs(data_dir) if (s := repo_summary(d))]

    @app.post("/api/ingest")
    def ingest(req: IngestRequest) -> dict:
        if req.model not in allowed_models:
            raise HTTPException(400, f"Unknown embedding model {req.model!r}")
        try:
            return jobs.submit(req.url, req.model).to_dict()
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return jobs.list()

    @app.post("/api/ask")
    def ask(req: AskRequest) -> StreamingResponse:
        index = SimpleIndex.load(data_dir, req.model, req.repo)
        if not index.chunks:
            where = req.repo or "any repo"
            raise HTTPException(400, f"No chunks embedded with {req.model!r} for {where}. "
                                     f"Add the repo with this embedding model first.")
        embedder = embedder_for(req.model)
        hits = retrieve(req.question, embedder, index, req.k)
        messages, used = build_messages(req.question, hits, context_budget(req.num_ctx))
        llm = make_llm(req.llm, num_ctx=req.num_ctx)

        def events():
            # One JSON object per line: sources first, then answer text as it
            # is generated, then done (or error).
            sources = [{"n": i, "label": source_label(h), "score": round(h.score, 3),
                        "repo": h.chunk["metadata"]["repo"], "path": h.chunk["metadata"]["path"],
                        "start_line": h.chunk["metadata"].get("start_line"),
                        "end_line": h.chunk["metadata"].get("end_line"),
                        "language": h.chunk["metadata"].get("language"),
                        "url": source_url(h), "note": h.note,
                        "text": chunk_body(h)} for i, h in enumerate(used, 1)]
            yield json.dumps({"type": "sources", "sources": sources}) + "\n"

            pieces: queue.Queue = queue.Queue()

            def generate():
                try:
                    llm.chat(messages, on_token=lambda t: pieces.put(("token", t)))
                    pieces.put(("done", None))
                except OllamaError as e:
                    pieces.put(("error", str(e)))
                except Exception as e:  # surface anything unexpected in the chat instead of hanging
                    pieces.put(("error", f"{type(e).__name__}: {e}"))

            threading.Thread(target=generate, daemon=True).start()
            while True:
                kind, value = pieces.get()
                if kind == "token":
                    yield json.dumps({"type": "token", "text": value}) + "\n"
                elif kind == "error":
                    yield json.dumps({"type": "error", "message": value}) + "\n"
                    return
                else:
                    yield json.dumps({"type": "done"}) + "\n"
                    return

        return StreamingResponse(events(), media_type="application/x-ndjson")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Local dashboard to add GitHub repos and chat with the RAG.")
    ap.add_argument("-d", "--data", default="rag_data", help="Data folder (default: rag_data)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="Address to listen on (default: 127.0.0.1, only this computer)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ollama-host", default=None, help="Default: $OLLAMA_HOST or localhost:11434")
    args = ap.parse_args()

    import uvicorn

    print(f"Dashboard: http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    uvicorn.run(create_app(Path(args.data), args.ollama_host), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
