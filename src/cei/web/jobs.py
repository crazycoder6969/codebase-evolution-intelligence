"""Background jobs: ingest + embed a GitHub repo without blocking the web server.

One worker thread runs jobs one at a time (embedding uses all CPU cores, so
running two at once would only make both slower). The web page polls job
status to show progress.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from cei.embed.base import Embedder
from cei.embed.run import embed_repo
from cei.ingest.github_to_rag import Settings, parse_github_url, process_repo


@dataclass
class Job:
    id: str
    url: str
    model: str
    status: str = "queued"     # queued -> ingesting -> embedding -> done | error
    message: str = "Waiting to start"
    done: int = 0              # chunks embedded so far
    total: int = 0             # chunks to embed
    repo: str | None = None    # "owner/repo" once known
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)


class JobRunner:
    def __init__(self, data_dir: Path, get_embedder: Callable[[str], Embedder],
                 on_finished: Callable[[], None] | None = None):
        self.data_dir = data_dir
        self.get_embedder = get_embedder
        self.on_finished = on_finished
        self.jobs: dict[str, Job] = {}
        self._queue: queue.Queue[Job] = queue.Queue()
        self._lock = threading.Lock()
        threading.Thread(target=self._work, daemon=True, name="ingest-worker").start()

    def submit(self, url: str, model: str) -> Job:
        owner, repo, _ = parse_github_url(url)  # raises ValueError for a bad URL
        job = Job(id=uuid.uuid4().hex[:12], url=url.strip(), model=model, repo=f"{owner}/{repo}")
        with self._lock:
            self.jobs[job.id] = job
        self._queue.put(job)
        return job

    def list(self, limit: int = 20) -> list[dict]:
        with self._lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [j.to_dict() for j in jobs[:limit]]

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            try:
                self._run(job)
            except Exception as e:  # report any failure on the job instead of crashing the worker
                job.status, job.message = "error", str(e) or type(e).__name__
                traceback.print_exc()
            finally:
                if self.on_finished:
                    self.on_finished()

    def _run(self, job: Job) -> None:
        job.status, job.message = "ingesting", "Cloning and chunking the repository"
        result = process_repo(job.url, self.data_dir, Settings())

        job.status, job.message = "embedding", f"Loading embedding model {job.model}"
        embedder = self.get_embedder(job.model)

        def progress(done: int, total: int) -> None:
            job.done, job.total = done, total
            job.message = f"Embedding chunks: {done}/{total}"

        job.message = "Embedding chunks"
        stats = embed_repo(Path(result["output_dir"]), embedder, progress=progress)
        job.done = job.total = stats["embedded"]
        job.status = "done"
        job.message = (f"Ready: {stats['chunks']} chunks from {result['files']} files "
                       f"({stats['embedded']} embedded, {stats['reused']} reused)")
