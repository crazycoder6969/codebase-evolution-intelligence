#!/usr/bin/env python3
"""
github_to_rag.py — Ingest GitHub repositories into RAG-ready JSONL.

For each repo URL it:
  1. Shallow-clones the repo (git must be installed).
  2. Walks the files, skipping binaries, vendored/build folders and huge files.
  3. Splits each file into chunks:
       - Python  -> by top-level functions/classes (via ast), falls back to lines
       - Markdown -> by headings
       - Others  -> line windows with overlap
       --chunker omnichunk uses the omnichunk library instead (optional);
       files it can't handle fall back to the built-in splitters above.
  4. Writes:
       output/<owner>__<repo>/documents.jsonl  one record per file (full text)
       output/<owner>__<repo>/chunks.jsonl     one record per chunk (embed these)
       output/<owner>__<repo>/repo_overview.md file tree + README, also added as a chunk
       output/<owner>__<repo>/repo_stats.json  size of the checkout and of what was ingested
       output/<owner>__<repo>/graph.json       code graph (see cei-analyze)
       output/<owner>__<repo>/summaries.jsonl  file/folder/repo summaries (embedded too)
       output/manifest.json                    summary of every repo processed

Each chunk record looks like:
  {
    "id": "owner/repo:path/to/file.py:12-48",
    "text": "...chunk text with a small header...",
    "metadata": {
      "repo": "owner/repo", "url": "...", "commit": "abc123", "branch": "main",
      "path": "path/to/file.py", "language": "python",
      "start_line": 12, "end_line": 48, "chunk_index": 2, "symbol": "def foo",
      "sha256": "..."
    }
  }
That shape loads directly into LangChain, LlamaIndex, Chroma, FAISS, etc.

Usage (after `pip install -e .`):
  cei-ingest https://github.com/psf/requests https://github.com/pallets/flask
  cei-ingest -f repos.txt -o rag_data
  cei-ingest URL --branch dev --max-chunk-lines 80
  cei-ingest URL --include-dir src --exclude-dir tests
  GITHUB_TOKEN=ghp_xxx cei-ingest https://github.com/me/private-repo

  (`python -m cei.ingest.github_to_rag ...` works too.)
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

SKIP_DIRS = {
    ".git", ".github", ".svn", ".hg", ".idea", ".vscode", "__pycache__",
    "node_modules", "bower_components", "vendor", "third_party",
    "venv", ".venv", "env", ".env", ".tox", ".mypy_cache", ".pytest_cache",
    "dist", "build", "target", "out", ".next", ".nuxt", "coverage",
    "site-packages", ".gradle", ".terraform",
}

SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "Pipfile.lock", "Cargo.lock", "composer.lock", "go.sum", ".DS_Store",
    ".gitignore", ".gitattributes", ".gitmodules", ".dockerignore",
}

# Shell-style patterns (fnmatch), checked against the file name. Secrets must
# never be indexed: their text would be stored in rag_data and sent to the LLM.
SKIP_FILE_PATTERNS = (
    # secrets and credentials
    ".env", ".env.*", "*.env", ".envrc", "*.pem", "*.key", "*.p12", "*.pfx",
    "*.keystore", "*.jks", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    ".netrc", ".npmrc", ".pypirc", "*.kdbx", "credentials.json", "secrets.*",
    # lock files and generated or minified code
    "*.lock", "*-lock.json", "*-lock.yaml", "*.min.js", "*.min.css", "*.map",
    "*.bundle.js",
)


def should_skip_file(name: str) -> bool:
    """True for files that must not be indexed (secrets, lock files, generated code)."""
    return name in SKIP_FILES or any(fnmatch.fnmatch(name, p) for p in SKIP_FILE_PATTERNS)

BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg", ".webp", ".tiff",
    ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".class", ".jar",
    ".pyc", ".pyo", ".whl", ".egg", ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".mkv", ".ttf", ".otf", ".woff", ".woff2", ".eot", ".psd", ".ai",
    ".pkl", ".pickle", ".h5", ".hdf5", ".pt", ".pth", ".onnx", ".npy", ".npz",
    ".parquet", ".feather", ".db", ".sqlite", ".sqlite3", ".xlsx", ".xls",
    ".docx", ".doc", ".pptx", ".ppt", ".min.js", ".min.css", ".map",
}

LANGUAGE_BY_EXT = {
    ".py": "python", ".ipynb": "jupyter", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java", ".kt": "kotlin",
    ".go": "go", ".rs": "rust", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp",
    ".cc": "cpp", ".cs": "csharp", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".scala": "scala", ".r": "r", ".R": "r", ".sql": "sql", ".sh": "shell",
    ".bash": "shell", ".ps1": "powershell", ".md": "markdown", ".rst": "rst",
    ".txt": "text", ".html": "html", ".css": "css", ".scss": "css",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".ini": "ini", ".cfg": "ini", ".xml": "xml", ".dockerfile": "docker",
}

SPECIAL_FILENAMES = {
    "Dockerfile": "docker", "Makefile": "make", "LICENSE": "text",
    "README": "markdown", "CMakeLists.txt": "cmake",
}


@dataclass
class Settings:
    max_file_bytes: int = 1_000_000   # skip files bigger than ~1 MB
    max_chunk_lines: int = 60         # target chunk size for line-based splitting
    overlap_lines: int = 10           # overlap between line windows
    max_chunk_chars: int = 6000       # hard cap per chunk (keeps embeddings happy)
    branch: str | None = None
    keep_clone: bool = False
    chunker: str = "builtin"          # "builtin" (code-aware, keeps symbol names) or "omnichunk"
    include_dirs: list[str] = field(default_factory=list)  # only these folders (+ root-level files)
    exclude_dirs: list[str] = field(default_factory=list)  # skip these folders


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

GITHUB_RE = re.compile(
    r"(?:https?://|git@)github\.com[/:]([^/\s]+)/([^/\s#?]+?)(?:\.git)?(?:/tree/([^\s#?]+))?/?$"
)


def parse_github_url(url: str) -> tuple[str, str, str | None]:
    """Return (owner, repo, branch_or_None) from a GitHub URL."""
    m = GITHUB_RE.match(url.strip())
    if not m:
        raise ValueError(f"Not a recognised GitHub repo URL: {url}")
    return m.group(1), m.group(2), m.group(3)


def run(cmd: list[str], cwd: str | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr.strip()}")
    return result.stdout.strip()


def clone_repo(owner: str, repo: str, branch: str | None, dest: Path) -> tuple[str, str]:
    """Shallow clone; returns (commit_sha, branch_name)."""
    token = os.environ.get("GITHUB_TOKEN")
    auth = f"{token}@" if token else ""
    clone_url = f"https://{auth}github.com/{owner}/{repo}.git"

    cmd = ["git", "clone", "--depth", "1", "--single-branch"]
    if branch:
        cmd += ["--branch", branch]
    cmd += [clone_url, str(dest)]
    try:
        run(cmd)
    except RuntimeError as e:
        # Don't leak the token in error messages
        raise RuntimeError(str(e).replace(token, "***") if token else str(e)) from None

    sha = run(["git", "rev-parse", "HEAD"], cwd=str(dest))
    br = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(dest))
    return sha, br


def detect_language(path: Path) -> str:
    if path.name in SPECIAL_FILENAMES:
        return SPECIAL_FILENAMES[path.name]
    return LANGUAGE_BY_EXT.get(path.suffix, LANGUAGE_BY_EXT.get(path.suffix.lower(), "text"))


def is_binary_file(path: Path) -> bool:
    name = path.name.lower()
    if any(name.endswith(ext) for ext in BINARY_EXTS):
        return True
    try:
        with open(path, "rb") as f:
            return b"\x00" in f.read(4096)
    except OSError:
        return True


def read_text(path: Path) -> str | None:
    for enc in ("utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except OSError:
            return None
    return None


def notebook_to_text(raw: str) -> str:
    """Flatten a Jupyter notebook to markdown + code (outputs dropped)."""
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    parts = []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if cell.get("cell_type") == "code":
            parts.append(f"```python\n{src}\n```")
        else:
            parts.append(src)
    return "\n\n".join(parts)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


# ----------------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------------

CHUNKERS = ("omnichunk", "builtin")


@dataclass
class Chunk:
    text: str
    start_line: int
    end_line: int
    symbol: str | None = None
    engine: str = "builtin"   # which splitter produced this chunk


def chunk_by_lines(lines: list[str], s: Settings, offset: int = 0) -> list[Chunk]:
    chunks = []
    step = max(1, s.max_chunk_lines - s.overlap_lines)
    i = 0
    while i < len(lines):
        window = lines[i:i + s.max_chunk_lines]
        text = "\n".join(window)
        if text.strip():
            chunks.append(Chunk(text, offset + i + 1, offset + i + len(window)))
        if i + s.max_chunk_lines >= len(lines):
            break
        i += step
    return chunks


def split_big(chunk: Chunk, lines: list[str], s: Settings) -> list[Chunk]:
    """If a structural chunk is too long, break it into line windows."""
    n = chunk.end_line - chunk.start_line + 1
    if n <= s.max_chunk_lines * 2 and len(chunk.text) <= s.max_chunk_chars:
        return [chunk]
    sub = chunk_by_lines(lines[chunk.start_line - 1:chunk.end_line], s, chunk.start_line - 1)
    for c in sub:
        c.symbol = chunk.symbol
    return sub


def chunk_python(text: str, s: Settings) -> list[Chunk]:
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return chunk_by_lines(lines, s)

    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if not nodes:
        return chunk_by_lines(lines, s)

    chunks: list[Chunk] = []
    cursor = 1
    for node in nodes:
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        end = node.end_lineno or start
        # Module-level code between definitions (imports, constants, etc.)
        if start > cursor:
            gap = "\n".join(lines[cursor - 1:start - 1])
            if gap.strip():
                chunks += split_big(Chunk(gap, cursor, start - 1, "module-level"), lines, s)
        kind = "class" if isinstance(node, ast.ClassDef) else "def"
        body = "\n".join(lines[start - 1:end])
        chunks += split_big(Chunk(body, start, end, f"{kind} {node.name}"), lines, s)
        cursor = end + 1
    if cursor <= len(lines):
        tail = "\n".join(lines[cursor - 1:])
        if tail.strip():
            chunks += split_big(Chunk(tail, cursor, len(lines), "module-level"), lines, s)
    return chunks


HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)")


def chunk_markdown(text: str, s: Settings) -> list[Chunk]:
    lines = text.splitlines()
    starts: list[tuple[int, str | None]] = [(0, None)]
    in_code = False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_code = not in_code
        m = HEADING_RE.match(line)
        if m and not in_code and i > 0:
            starts.append((i, m.group(2).strip()))
    if starts[0][0] == 0 and lines and HEADING_RE.match(lines[0]):
        starts[0] = (0, HEADING_RE.match(lines[0]).group(2).strip())

    chunks = []
    for idx, (start, title) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else len(lines)
        body = "\n".join(lines[start:end])
        if body.strip():
            chunks += split_big(Chunk(body, start + 1, end, title), lines, s)
    return chunks


def chunk_with_omnichunk(text: str, path: str) -> list[Chunk]:
    """Split with the omnichunk library. Raises if omnichunk can't handle the file."""
    import omnichunk  # optional dependency: pip install "omnichunk>=2.3"

    out = []
    for c in omnichunk.chunk(path, text):
        symbol = None
        scope = getattr(c.context, "scope", None) or []
        if scope:  # innermost enclosing class/function, e.g. "class SigningAlgorithm"
            inner = scope[-1]
            kind = getattr(inner.type, "value", "")
            symbol = f"{kind} {inner.name}".strip()
        # omnichunk line numbers are 0-based and inclusive; ours are 1-based and inclusive.
        lines = c.line_range
        start, end = (lines.start + 1, lines.end + 1) if lines else (1, 1)
        out.append(Chunk(c.text, start, end, symbol, engine="omnichunk"))
    return out


def chunk_file(text: str, language: str, s: Settings, path: str | None = None) -> list[Chunk]:
    chunks = None
    if s.chunker == "omnichunk" and path:
        try:
            chunks = chunk_with_omnichunk(text, path)
        except Exception:  # language or file omnichunk can't handle: use the built-in splitter
            chunks = None
    if chunks is None:
        if language == "python":
            chunks = chunk_python(text, s)
        elif language in ("markdown", "jupyter", "rst"):
            chunks = chunk_markdown(text, s)
        else:
            chunks = chunk_by_lines(text.splitlines(), s)
    # Hard character cap as a last safety net
    out = []
    for c in chunks:
        if len(c.text) <= s.max_chunk_chars:
            out.append(c)
        else:
            for k in range(0, len(c.text), s.max_chunk_chars):
                out.append(Chunk(c.text[k:k + s.max_chunk_chars], c.start_line, c.end_line,
                                 c.symbol, c.engine))
    return out


# ----------------------------------------------------------------------------
# Repo processing
# ----------------------------------------------------------------------------

def _dir_matches(rel_dir: str, entries: list[str]) -> bool:
    """An entry without "/" matches a folder of that name anywhere ("tests");
    an entry with "/" matches that path and everything under it ("docs/old")."""
    parts = rel_dir.split("/")
    for entry in entries:
        entry = entry.strip("/").removeprefix("./")
        if not entry:
            continue
        if "/" in entry:
            if rel_dir == entry or rel_dir.startswith(entry + "/"):
                return True
        elif entry in parts:
            return True
    return False


def iter_files(root: Path, s: Settings):
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not _dir_matches(f"{rel_dir}/{d}".lstrip("/"), s.exclude_dirs))
        # With --include-dir, keep root-level files (README, pyproject.toml, ...)
        # plus files under the included folders.
        if s.include_dirs and rel_dir and not _dir_matches(rel_dir, s.include_dirs):
            continue
        for name in sorted(filenames):
            if should_skip_file(name):
                continue
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            try:
                if p.stat().st_size > s.max_file_bytes or p.stat().st_size == 0:
                    continue
            except OSError:
                continue
            if is_binary_file(p):
                continue
            yield p


def repo_stats(clone_dir: Path, repo_out: Path) -> dict:
    """Size of the checkout (all files, .git excluded) and of what was ingested,
    so "how big is this repo?" can be answered from the repo summary."""
    total_files = total_bytes = 0
    by_ext: dict[str, list[int]] = {}
    for dirpath, dirnames, filenames in os.walk(clone_dir):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames:
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            total_files += 1
            total_bytes += size
            ext = p.suffix.lower() or "(none)"
            by_ext.setdefault(ext, [0, 0])
            by_ext[ext][0] += 1
            by_ext[ext][1] += size
    ingested_files = ingested_bytes = ingested_lines = 0
    with open(repo_out / "documents.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            ingested_files += 1
            ingested_bytes += len(d["text"].encode("utf-8"))
            ingested_lines += d["metadata"].get("lines", 0)
    top = sorted(by_ext.items(), key=lambda kv: -kv[1][1])[:8]
    return {"checkout_files": total_files, "checkout_bytes": total_bytes,
            "ingested_files": ingested_files, "ingested_bytes": ingested_bytes,
            "ingested_lines": ingested_lines,
            "largest_types": [{"ext": e, "files": n, "bytes": b} for e, (n, b) in top]}


def analyze(repo_out: Path) -> dict | None:
    """Code graph + file/folder/repo summary cards (no LLM; see cei-analyze).
    A failure here must not lose the ingested chunks, so it only warns."""
    try:
        from cei.summarize.run import analyze_repo
        stats = analyze_repo(repo_out)
    except Exception as e:  # noqa: BLE001
        print(f"    analysis skipped: {type(e).__name__}: {e}")
        return None
    print(f"    graph: {stats['graph_nodes']} nodes, {stats['imports']} imports; "
          f"summaries: {stats['files']} files, {stats['folders']} folders, 1 repo")
    return stats


def build_tree(paths: list[str], limit: int = 400) -> str:
    shown = paths[:limit]
    extra = f"\n... and {len(paths) - limit} more files" if len(paths) > limit else ""
    return "\n".join(shown) + extra


def process_repo(url: str, out_root: Path, s: Settings) -> dict:
    owner, repo, url_branch = parse_github_url(url)
    full_name = f"{owner}/{repo}"
    branch = s.branch or url_branch
    print(f"\n==> {full_name}" + (f" (branch: {branch})" if branch else ""))

    work = Path(tempfile.mkdtemp(prefix="gh2rag_"))
    clone_dir = work / repo
    try:
        commit, branch_name = clone_repo(owner, repo, branch, clone_dir)
        print(f"    cloned @ {commit[:10]} on {branch_name}")

        repo_out = out_root / f"{owner}__{repo}"
        repo_out.mkdir(parents=True, exist_ok=True)

        base_meta = {"repo": full_name, "url": f"https://github.com/{full_name}",
                     "commit": commit, "branch": branch_name}

        file_paths: list[str] = []
        readme_text = ""
        lang_counts: dict[str, int] = {}
        n_chunks = 0

        with open(repo_out / "documents.jsonl", "w", encoding="utf-8") as docs_f, \
             open(repo_out / "chunks.jsonl", "w", encoding="utf-8") as chunks_f:

            for path in iter_files(clone_dir, s):
                rel = path.relative_to(clone_dir).as_posix()
                raw = read_text(path)
                if raw is None or not raw.strip():
                    continue
                language = detect_language(path)
                text = notebook_to_text(raw) if language == "jupyter" else raw

                file_paths.append(rel)
                lang_counts[language] = lang_counts.get(language, 0) + 1
                if not readme_text and path.parent == clone_dir and path.stem.lower() == "readme":
                    readme_text = text

                file_hash = sha256(text)
                docs_f.write(json.dumps({
                    "id": f"{full_name}:{rel}",
                    "text": text,
                    "metadata": {**base_meta, "path": rel, "language": language,
                                 "lines": text.count("\n") + 1, "sha256": file_hash},
                }, ensure_ascii=False) + "\n")

                for idx, c in enumerate(chunk_file(text, language, s, rel)):
                    # A short header gives the embedding model context about where the chunk lives
                    header = f"Repository: {full_name}\nFile: {rel}\n"
                    if c.symbol:
                        header += f"Section: {c.symbol}\n"
                    chunks_f.write(json.dumps({
                        "id": f"{full_name}:{rel}:{c.start_line}-{c.end_line}:{idx}",
                        "text": header + "\n" + c.text,
                        "metadata": {**base_meta, "path": rel, "language": language,
                                     "start_line": c.start_line, "end_line": c.end_line,
                                     "chunk_index": idx, "symbol": c.symbol,
                                     "chunker": c.engine, "sha256": sha256(c.text)},
                    }, ensure_ascii=False) + "\n")
                    n_chunks += 1

            # Repo overview: answers "what is this repo / where is X" style questions
            overview = (
                f"# Repository overview: {full_name}\n\n"
                f"URL: https://github.com/{full_name}\nBranch: {branch_name}\nCommit: {commit}\n\n"
                f"## Languages (file counts)\n"
                + "\n".join(f"- {k}: {v}" for k, v in sorted(lang_counts.items(), key=lambda x: -x[1]))
                + f"\n\n## File tree\n```\n{build_tree(file_paths)}\n```\n"
                + (f"\n## README (excerpt)\n{readme_text[:3000]}\n" if readme_text else "")
            )
            (repo_out / "repo_overview.md").write_text(overview, encoding="utf-8")
            chunks_f.write(json.dumps({
                "id": f"{full_name}:__overview__",
                "text": overview[:s.max_chunk_chars],
                "metadata": {**base_meta, "path": "__overview__", "language": "markdown",
                             "start_line": None, "end_line": None, "chunk_index": 0,
                             "symbol": "repo overview", "chunker": "overview",
                             "sha256": sha256(overview)},
            }, ensure_ascii=False) + "\n")
            n_chunks += 1

        print(f"    {len(file_paths)} files -> {n_chunks} chunks  ({repo_out})")
        stats = repo_stats(clone_dir, repo_out)
        (repo_out / "repo_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        analysis = analyze(repo_out)
        return {**base_meta, "status": "ok", "files": len(file_paths), "chunks": n_chunks,
                "languages": lang_counts, "output_dir": str(repo_out), "analysis": analysis}

    finally:
        if s.keep_clone:
            print(f"    clone kept at {clone_dir}")
        else:
            shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Convert GitHub repos into RAG-ready JSONL chunks.")
    ap.add_argument("urls", nargs="*", help="GitHub repo URLs")
    ap.add_argument("-f", "--file", help="Text file with one repo URL per line (# for comments)")
    ap.add_argument("-o", "--output", default="rag_data", help="Output folder (default: rag_data)")
    ap.add_argument("--branch", help="Branch/tag to clone for all repos (default: repo default)")
    ap.add_argument("--max-file-kb", type=int, default=1000, help="Skip files larger than this")
    ap.add_argument("--max-chunk-lines", type=int, default=60)
    ap.add_argument("--overlap-lines", type=int, default=10)
    ap.add_argument("--max-chunk-chars", type=int, default=6000)
    ap.add_argument("--keep-clone", action="store_true", help="Don't delete the cloned repos")
    ap.add_argument("--chunker", choices=CHUNKERS, default="builtin",
                    help="builtin (default) or omnichunk. Re-run cei-ingest to switch a repo.")
    ap.add_argument("--include-dir", action="append", default=[], metavar="DIR",
                    help="Only ingest this folder (repeatable). Root-level files are always kept.")
    ap.add_argument("--exclude-dir", action="append", default=[], metavar="DIR",
                    help="Skip this folder (repeatable), e.g. tests or docs/old")
    args = ap.parse_args()

    urls = list(args.urls)
    if args.file:
        for line in Path(args.file).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    if not urls:
        ap.error("Give at least one repo URL, or use -f repos.txt")
    if shutil.which("git") is None:
        sys.exit("git is not installed or not on PATH.")

    if args.chunker == "omnichunk":
        try:
            import omnichunk  # noqa: F401
        except ImportError:
            sys.exit('omnichunk is not installed. Run: pip install "omnichunk>=2.3"\n'
                     "or ingest with: --chunker builtin")

    s = Settings(max_file_bytes=args.max_file_kb * 1024, max_chunk_lines=args.max_chunk_lines,
                 overlap_lines=args.overlap_lines, max_chunk_chars=args.max_chunk_chars,
                 branch=args.branch, keep_clone=args.keep_clone, chunker=args.chunker,
                 include_dirs=args.include_dir, exclude_dirs=args.exclude_dir)

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    for url in dict.fromkeys(urls):  # de-duplicate, keep order
        try:
            results.append(process_repo(url, out_root, s))
        except Exception as e:  # keep going if one repo fails
            print(f"    FAILED: {e}")
            results.append({"url": url, "status": "error", "error": str(e)})

    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(),
                "settings": asdict(s), "repos": results}
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ok = sum(r["status"] == "ok" for r in results)
    print(f"\nDone: {ok}/{len(results)} repos ingested. Manifest: {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
