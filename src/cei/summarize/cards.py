"""Summary cards for every file, every folder and the whole repository.

A card is a short, factual description put together WITHOUT an LLM, from
what the repository already says about itself: module docstrings, class and
function names with their docstrings, README and documentation sections,
project metadata (pyproject.toml, package.json) and the code graph (who
imports what, entry points). Cards are written to summaries.jsonl and
embedded next to the code chunks, so questions about purpose and structure
can find them. Optional LLM summaries (llm.py) are added on top of them.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from cei.graph.build import CodeGraph
from cei.summarize.structured import describe, is_data_file, is_structured

CODE_LANGUAGES = ("python", "javascript", "typescript", "java", "kotlin", "go", "rust", "c", "cpp",
                  "csharp", "ruby", "php", "swift", "scala", "r", "shell", "powershell", "sql", "jupyter")
DOC_LANGUAGES = ("markdown", "rst")
OVERVIEW_HEADINGS = re.compile(
    r"overview|architecture|introduction|about|summary|purpose|what is|how it works|design|motivation",
    re.IGNORECASE)
SETEXT_RE = re.compile(r"^\s{0,3}(=+|-{2,})\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
COMMENT_RE = re.compile(r"^\s*(#|//|--|;|/\*+|\*)\s?(.*)$")


@dataclass
class Card:
    level: str          # "file", "folder" or "repo"
    path: str           # file or folder path; "__repo__" for the repository
    text: str           # the card itself
    purpose: str = ""   # one line, used when this card is listed inside a bigger one
    language: str = ""
    kind: str = ""      # "data" for data files and folders holding only data, "config" for config files


# ---------------------------------------------------------------------------
# Reading what files say about themselves
# ---------------------------------------------------------------------------

RST_UNDERLINE = re.compile(r"""^([=\-~^"'`#*+:.])\1{2,}\s*$""")
RST_FIELD = re.compile(r"^:[\w -]+:(\s|$)")   # ":param x: ..." but not ":class:`X`"
RST_ROLE = re.compile(r":[a-z]+(?::[a-z]+)?:`~?\.?([^`<]+?)(?:\s*<[^>]*>)?`")


def plain(text: str) -> str:
    """Drop reStructuredText/Markdown markup that only adds noise:
    :class:`.Signer` -> Signer, ``code`` -> code, [text](url) -> text."""
    text = RST_ROLE.sub(r"\1", text)
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)
    return text


def _events(text: str, rst: bool):
    """("heading", level, title) / ("line", text) / ("break",) for a document."""
    lines = text.splitlines()
    in_code = False
    rst_levels: list[str] = []
    i = 0
    while i < len(lines):
        line, stripped = lines[i], lines[i].strip()
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if rst:
            if RST_UNDERLINE.match(line) and i + 2 < len(lines) and RST_UNDERLINE.match(lines[i + 2]) \
                    and lines[i + 1].strip():                      # over- and underlined title
                key = "over" + line.strip()[0]
                if key not in rst_levels:
                    rst_levels.append(key)
                yield ("heading", rst_levels.index(key) + 1, lines[i + 1].strip())
                i += 3
                continue
            if stripped and RST_UNDERLINE.match(nxt) and len(nxt.strip()) >= len(stripped) \
                    and not RST_UNDERLINE.match(line):             # underlined title
                key = nxt.strip()[0]
                if key not in rst_levels:
                    rst_levels.append(key)
                yield ("heading", rst_levels.index(key) + 1, stripped)
                i += 2
                continue
            # directives, comments, field lists and indented blocks are not prose
            if stripped.startswith("..") or RST_FIELD.match(stripped) or (line[:1].isspace() and stripped):
                yield ("break",)
                i += 1
                continue
        else:
            if stripped.startswith(("```", "~~~")):
                in_code = not in_code
                yield ("break",)
                i += 1
                continue
            if in_code:
                i += 1
                continue
            m = HEADING_RE.match(line)
            if m:
                yield ("heading", len(m.group(1)), m.group(2).strip())
                i += 1
                continue
            if stripped and not _is_decoration(stripped) and SETEXT_RE.match(nxt):   # Title\n=====
                yield ("heading", 1 if nxt.strip()[0] == "=" else 2, stripped)
                i += 2
                continue
        if not stripped or _is_decoration(stripped):
            yield ("break",)
        else:
            yield ("line", stripped)
        i += 1


def doc_outline(text: str, rst: bool = False, body_chars: int = 600) -> list[tuple[int, str, str]]:
    """(level, heading, opening prose under it) for every heading of a Markdown
    or reStructuredText document, skipping code. Text before the first
    heading gets level 0 and an empty heading."""
    sections = [{"level": 0, "head": "", "paras": [[]]}]
    for ev in _events(text, rst):
        cur = sections[-1]
        if ev[0] == "heading":
            sections.append({"level": ev[1], "head": plain(ev[2]), "paras": [[]]})
        elif ev[0] == "break":
            if cur["paras"][-1]:
                cur["paras"].append([])
        elif sum(len(" ".join(p)) for p in cur["paras"]) < body_chars:
            cur["paras"][-1].append(ev[1])
    out = []
    for c in sections:
        body = " ".join(" ".join(p) for p in c["paras"] if p)
        if c["head"] or body:
            out.append((c["level"], c["head"], _clip(plain(body), body_chars)))
    return out


def markdown_outline(text: str) -> list[tuple[int, str, str]]:
    return doc_outline(text)


def _is_decoration(line: str) -> bool:
    """Badges, images, HTML, tables and rules carry no prose."""
    return line.startswith(("![", "[![", "<", "|", "---", "===", "***", "> [!")) or line in ("-", "*")


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def doc_intro(text: str, rst: bool = False) -> tuple[str, str]:
    """(title, opening prose) of a document."""
    outline = doc_outline(text, rst)
    title = next((h for _, h, _ in outline if h), "")
    intro = next((body for _, _, body in outline if body), "")
    return title, intro


def markdown_intro(text: str) -> tuple[str, str]:
    return doc_intro(text)


def leading_comment(text: str, max_lines: int = 3) -> str:
    """The comment block at the top of a source file (after a shebang)."""
    lines = []
    for line in text.splitlines()[:40]:
        if line.startswith("#!") and not lines:
            continue
        m = COMMENT_RE.match(line)
        if m and m.group(2).strip():
            lines.append(m.group(2).strip().rstrip("*/").strip())
            if len(lines) >= max_lines:
                break
        elif lines or line.strip():
            break
    return _clip(" ".join(lines), 300)


def project_metadata(documents: dict[str, dict]) -> dict:
    """name, description and scripts from pyproject.toml, setup.cfg or package.json."""
    meta: dict = {}
    doc = documents.get("pyproject.toml")
    if doc:
        try:
            import tomllib
            project = tomllib.loads(doc["text"]).get("project", {})
            meta = {"name": project.get("name"), "description": project.get("description"),
                    "scripts": project.get("scripts") or {}}
        except Exception:  # Python 3.10 has no tomllib, or invalid TOML
            m = re.search(r'^description\s*=\s*"(.*?)"', doc["text"], re.MULTILINE)
            if m:
                meta = {"description": m.group(1)}
    doc = documents.get("package.json")
    if doc and not meta.get("description"):
        try:
            data = json.loads(doc["text"])
            meta = {"name": data.get("name"), "description": data.get("description"),
                    "scripts": data.get("bin") if isinstance(data.get("bin"), dict) else {}}
        except ValueError:
            pass
    return {k: v for k, v in meta.items() if v}


def file_purpose(doc: dict, graph: CodeGraph | None, meta: dict) -> str:
    path = doc["metadata"]["path"]
    lang = doc["metadata"].get("language", "")
    text = doc["text"]
    if lang == "python" and graph and path in graph.nodes:
        doc_text = plain(graph.nodes[path].get("doc", ""))
        if doc_text:
            return doc_text
        # No module docstring: describe it by its main classes/functions.
        main = [n for n in graph.symbols_in(path) if "." not in n["name"]
                and not n["name"].startswith("_")][:3]
        return "; ".join(f"{n['name']}" + (f" - {plain(n['doc'])}" if n.get("doc") else "")
                         for n in main)
    if lang in DOC_LANGUAGES or lang == "jupyter":
        title, intro = doc_intro(text, rst=(lang == "rst"))
        return _clip(f"{title}: {intro}" if title and intro else title or intro, 300)
    if path in ("pyproject.toml", "package.json", "setup.cfg"):
        desc = meta.get("description")
        return f"Project configuration{': ' + desc if desc else ''}"
    if path.rsplit("/", 1)[-1].upper().startswith("LICENSE"):
        return "License"
    return leading_comment(text)


# ---------------------------------------------------------------------------
# Building cards
# ---------------------------------------------------------------------------

def folder_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def build_cards(documents: list[dict], graph: CodeGraph | None,
                file_notes: dict[str, str] | None = None,
                folder_notes: dict[str, str] | None = None,
                stats: dict | None = None) -> list[Card]:
    """Cards for every file, every folder that holds files, and the repo.

    `file_notes` / `folder_notes` replace the one-line purpose shown when a
    file is listed in its folder's card (or a folder in the repo card); the
    LLM pass uses them to feed its own summaries upward.
    """
    file_notes = file_notes or {}
    folder_notes = folder_notes or {}
    by_path = {d["metadata"]["path"]: d for d in documents}
    meta = project_metadata(by_path)
    scripts_by_path: dict[str, list[str]] = defaultdict(list)
    if graph:
        for ep in graph.data.get("entry_points", []):
            if ep.get("path"):
                scripts_by_path[ep["path"]].append(
                    f"console command `{ep['name']}`" if ep["kind"] == "script" else "runs as a script")

    cards: list[Card] = []
    purposes: dict[str, str] = {}
    for path, doc in by_path.items():
        card = _file_card(doc, graph, meta, scripts_by_path.get(path, []))
        purposes[path] = file_notes.get(path) or card.purpose
        cards.append(card)

    folders: dict[str, list[str]] = defaultdict(list)
    for path in by_path:
        folders[folder_of(path)].append(path)
    # make sure every ancestor folder exists, so subfolders are listed
    for folder in list(folders):
        parts = folder.split("/") if folder else []
        for i in range(1, len(parts)):
            folders.setdefault("/".join(parts[:i]), [])

    data_files = {c.path for c in cards if c.kind == "data"}
    folder_purposes: dict[str, str] = {}
    for folder in sorted(folders, key=lambda f: -f.count("/")):  # deepest first
        if not folder:
            continue
        card = _folder_card(folder, folders, by_path, purposes, folder_purposes, graph)
        inside = [p for p in by_path if p.startswith(folder + "/")]
        if inside and all(p in data_files or by_path[p]["metadata"].get("language") not in
                          CODE_LANGUAGES + DOC_LANGUAGES for p in inside):
            card.kind = "data"          # nothing but data/config files, at any depth
        folder_purposes[folder] = folder_notes.get(folder) or card.purpose
        cards.append(card)

    cards.append(_repo_card(documents, by_path, meta, folders, folder_purposes, purposes, graph, stats,
                            [c for c in cards if c.kind == "config"]))
    return cards


def _file_card(doc: dict, graph: CodeGraph | None, meta: dict, entry: list[str]) -> Card:
    m = doc["metadata"]
    path, lang = m["path"], m.get("language", "text")
    purpose = file_purpose(doc, graph, meta)
    lines = [f"File: {path} ({lang}, {m.get('lines', doc['text'].count(chr(10)) + 1)} lines)"]
    module_doc = bool(graph and graph.nodes.get(path, {}).get("doc"))
    if purpose and (lang != "python" or module_doc):  # else "Defines" below says it
        lines.append(f"Purpose: {purpose}")
    if graph and lang == "python":
        symbols = [n for n in graph.symbols_in(path) if "." not in n["name"]]
        if symbols:
            shown = [f"{n['signature']}" + (f": {plain(n['doc'])}" if n.get("doc") else "")
                     for n in symbols[:12]]
            more = f" (+{len(symbols) - 12} more)" if len(symbols) > 12 else ""
            lines.append("Defines: " + "; ".join(shown) + more)
            methods = sum(1 for n in graph.symbols_in(path) if "." in n["name"])
            if methods:
                lines.append(f"Methods in its classes: {methods}")
        uses = graph.imports_of(path)
        if uses:
            lines.append("Uses (from this repo): " + ", ".join(uses[:10]))
        ext = graph.data.get("external_imports", {}).get(path, [])
        if ext:
            lines.append("External libraries: " + ", ".join(ext[:10]))
        used_by = graph.imported_by(path)
        if used_by:
            lines.append("Used by: " + ", ".join(used_by[:10]) + (" ..." if len(used_by) > 10 else ""))
    if entry:
        lines.append("Entry point: " + ", ".join(entry))
    kind = ""
    if is_structured(path, lang):
        n_lines = m.get("lines", doc["text"].count("\n") + 1)
        kind = "data" if is_data_file(path, lang, n_lines) else "config"
        lines[0] = lines[0][:-1] + f", {kind})"
        described = describe(path, lang, doc["text"])
        text_len = 0
        for line in described:
            if text_len > 2500:
                break
            lines.append(_clip(line, 900))
            text_len += len(lines[-1])
        if not purpose and described:
            purpose = _clip(described[0], 200)
    if lang in DOC_LANGUAGES or lang == "jupyter":
        heads = [h for lvl, h, _ in doc_outline(doc["text"], rst=(lang == "rst")) if h and 1 <= lvl <= 3]
        if len(heads) > 1:
            lines.append("Sections: " + "; ".join(heads[:15]))
    short = purpose or (f"defines {', '.join(n['name'] for n in graph.symbols_in(path) if '.' not in n['name'])}"
                        if graph and graph.symbols_in(path) else "")
    return Card("file", path, "\n".join(lines), _clip(short, 160), lang, kind)


def _folder_card(folder, folders, by_path, purposes, folder_purposes, graph) -> Card:
    files = sorted(folders[folder])
    subfolders = sorted(f for f in folders if folder_of(f) == folder and f)
    langs = Counter(by_path[f]["metadata"].get("language", "text") for f in files)
    purpose = ""
    for name in ("README.md", "README.rst", "README", "__init__.py"):
        p = f"{folder}/{name}"
        if p in purposes and purposes[p]:
            purpose = purposes[p]
            break

    lang_text = ", ".join(f"{k} {v}" for k, v in langs.most_common())
    lines = [f"Folder: {folder}/ ({len(files)} files" + (f": {lang_text}" if lang_text else "") + ")"]
    if purpose:
        lines.append(f"Purpose: {purpose}")
    if files:
        lines.append("Files:")
        for f in files[:40]:
            note = purposes.get(f, "")
            lines.append(f"- {f.rsplit('/', 1)[-1]}" + (f": {_clip(note, 160)}" if note else ""))
        if len(files) > 40:
            lines.append(f"- ... and {len(files) - 40} more")
    if subfolders:
        lines.append("Subfolders:")
        for sub in subfolders[:30]:
            note = folder_purposes.get(sub, "")
            lines.append(f"- {sub.rsplit('/', 1)[-1]}/" + (f": {_clip(note, 160)}" if note else ""))
    if graph:
        deps = graph.folder_dependencies()
        out = sorted(((b, n) for (a, b), n in deps.items() if a == folder), key=lambda x: -x[1])
        into = sorted(((a, n) for (a, b), n in deps.items() if b == folder), key=lambda x: -x[1])
        if out:
            lines.append("Depends on: " + ", ".join(f"{b or '(root)'}/ ({n})" for b, n in out[:8]))
        if into:
            lines.append("Used by: " + ", ".join(f"{a or '(root)'}/ ({n})" for a, n in into[:8]))
    if not purpose:
        if graph:  # the files the rest of the code uses most come first
            files = sorted(files, key=lambda f: -len(graph.imported_by(f)))
        named = [f.rsplit("/", 1)[-1] for f in files[:4]] + [s.rsplit("/", 1)[-1] + "/" for s in subfolders[:3]]
        purpose = "contains " + ", ".join(named) if named else ""
    return Card("folder", folder, "\n".join(lines), _clip(purpose, 160))


def _size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def _repo_card(documents, by_path, meta, folders, folder_purposes, purposes, graph,
               stats: dict | None = None, config_cards: list[Card] | None = None) -> Card:
    first = documents[0]["metadata"] if documents else {}
    repo = first.get("repo", "")
    lines = [f"Repository: {repo}"]
    if meta.get("description"):
        lines.append(f"Description: {meta['description']}")

    readme = next((by_path[p] for p in ("README.md", "README.rst", "README", "readme.md", "Readme.md")
                   if p in by_path), None)
    readme_rst = bool(readme) and readme["metadata"]["path"].lower().endswith(".rst")
    if readme:
        outline = doc_outline(readme["text"], rst=readme_rst)
        title, intro = doc_intro(readme["text"], rst=readme_rst)
        lines.append(f"README: {title}" + (f" - {intro}" if intro else ""))
        heads = [h for lvl, h, _ in outline if h and 2 <= lvl <= 3]
        if heads:
            lines.append("README sections: " + "; ".join(heads[:15]))

    langs = Counter(d["metadata"].get("language", "text") for d in documents)
    lines.append("Languages (files): " + ", ".join(f"{k} {v}" for k, v in langs.most_common(8)))
    if stats:
        biggest = ", ".join(f"{t['ext']} {_size(t['bytes'])}" for t in stats.get("largest_types", [])[:5])
        lines.append(f"Size: {stats['checkout_bytes']:,} bytes ({_size(stats['checkout_bytes'])}) in "
                     f"{stats['checkout_files']} files in the checkout, .git excluded"
                     + (f"; largest file types: {biggest}" if biggest else "")
                     + f". Ingested: {stats['ingested_files']} text files, {stats['ingested_lines']} lines, "
                     f"{_size(stats['ingested_bytes'])}.")

    top = sorted(f for f in folders if f and "/" not in f)
    if top or any(folder_of(p) == "" for p in by_path):
        lines.append("Layout:")
        for f in top[:25]:
            lines.append(f"- {f}/" + (f" — {folder_purposes[f]}" if folder_purposes.get(f) else ""))
            if f in ("src", "lib", "packages", "apps"):  # show one more level for source roots
                for sub in sorted(s for s in folders if folder_of(s) == f)[:12]:
                    lines.append(f"  - {sub}/" + (f" — {folder_purposes[sub]}" if folder_purposes.get(sub) else ""))
        root_files = sorted(p for p in by_path if folder_of(p) == "")
        if root_files:
            lines.append("- root files: " + ", ".join(root_files[:15]))

    if graph:
        core = [(p, n) for p, n in graph.most_imported(8) if n > 1]
        if core:
            lines.append("Most used modules: " + ", ".join(f"{p} (imported by {n})" for p, n in core))
        eps = graph.data.get("entry_points", [])
        if eps:
            shown = [f"{e['name']} -> {e['target']}" if e["kind"] == "script" else f"{e['path']} (script)"
                     for e in eps[:10]]
            lines.append("Entry points: " + "; ".join(shown))

    docs = []
    for path, doc in sorted(by_path.items()):
        if doc is readme or doc["metadata"].get("language") not in DOC_LANGUAGES:
            continue
        for _, head, body in doc_outline(doc["text"], rst=(doc["metadata"].get("language") == "rst")):
            if head and body and OVERVIEW_HEADINGS.search(head):
                docs.append(f"- {path} - {head}: {_clip(body, 400)}")
                break
        else:
            if purposes.get(path):
                docs.append(f"- {path}: {_clip(purposes[path], 200)}")
    if docs:
        lines.append("Documentation:")
        lines += docs[:12]
    configs = []
    for card in config_cards or []:
        values = [line for line in card.text.splitlines() if line.startswith("Values of")]
        if values:
            configs.append(f"- {card.path}: " + _clip("; ".join(values), 500))
    if configs:
        lines.append("Configuration:")
        lines += configs[:10]
    if first.get("commit"):
        lines.append(f"Commit: {first['commit'][:12]} on {first.get('branch', '?')}")
    purpose = meta.get("description") or (doc_intro(readme["text"], rst=readme_rst)[1] if readme else "")
    return Card("repo", "__repo__", "\n".join(lines), _clip(purpose, 300))


# ---------------------------------------------------------------------------
# Records for summaries.jsonl
# ---------------------------------------------------------------------------

def card_records(cards: list[Card], documents: list[dict], llm_summaries: dict[str, str] | None = None,
                 llm_name: str | None = None) -> list[dict]:
    """Turn cards into records shaped like chunks, so they are embedded and
    retrieved the same way. metadata.kind == "summary", metadata.level says which."""
    import hashlib

    llm_summaries = llm_summaries or {}
    first = documents[0]["metadata"] if documents else {}
    base = {k: first.get(k) for k in ("repo", "url", "commit", "branch")}
    out = []
    for card in cards:
        key = f"{card.level}:{card.path}"
        text = card.text
        if llm_summaries.get(key):
            text += f"\nSummary ({llm_name or 'LLM'}): {llm_summaries[key]}"
        if card.level == "repo":
            header = "Repository summary\n"
        else:
            header = f"Repository: {base['repo']}\n{card.level.title()} summary: {card.path}\n"
        out.append({
            "id": f"{base['repo']}:summary:{key}",
            "text": header + "\n" + text,
            "metadata": {**base, "path": card.path, "language": "text", "start_line": None,
                         "end_line": None, "chunk_index": 0, "symbol": f"{card.level} summary",
                         "kind": "summary", "level": card.level, "chunker": "summary",
                         "source_language": card.language, "file_kind": card.kind,
                         "sha256": hashlib.sha256(text.encode()).hexdigest()},
        })
    return out
