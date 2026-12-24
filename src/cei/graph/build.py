"""Build a code graph of a repository from Python's `ast` (no LLM, no network).

Input:  rag_data/<owner>__<repo>/documents.jsonl   (full text of every file)
Output: rag_data/<owner>__<repo>/graph.json

Nodes                                      Edges
  module    one per Python file             defines   module -> class/function, class -> method
  class     top-level classes                imports   module -> module (inside the repo only)
  function  top-level functions and methods  inherits  class -> base class
                                             calls     function -> function (best effort)

"calls" edges are approximate: they cover direct calls to names defined or
imported in the same file, `self.method()` inside a class, and `module.func()`
on an imported module. Dynamic dispatch, decorators and the like are missed.
Python only for now; other files appear in summaries but not in the graph.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

GRAPH_VERSION = 1
STDLIB = set(getattr(sys, "stdlib_module_names", ())) - {"test"}


def first_paragraph(text: str | None, limit: int = 300) -> str:
    """First paragraph of a docstring, on one line."""
    if not text:
        return ""
    para = text.strip().split("\n\n", 1)[0]
    para = " ".join(para.split())
    return para if len(para) <= limit else para[:limit - 3].rstrip() + "..."


def module_parts(path: str) -> list[str]:
    """'src/pkg/mod.py' -> ['src', 'pkg', 'mod'];  'pkg/__init__.py' -> ['pkg']."""
    parts = path[:-3].split("/") if path.endswith(".py") else path.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


@dataclass
class _FileInfo:
    path: str
    tree: ast.Module
    parts: list[str]
    # local name -> node id, for names defined at the top of the file
    defs: dict[str, str] = field(default_factory=dict)
    # local name -> ("module", path) or ("symbol", path, name), from imports
    imported: dict[str, tuple] = field(default_factory=dict)


class _Resolver:
    """Maps import names to files of the repo."""

    def __init__(self, paths: list[str]):
        # folders with an __init__.py are packages: inside them a bare
        # "import x" is absolute, so it never means a sibling x.py
        self.packages = {p.rsplit("/", 1)[0] if "/" in p else "" for p in paths if p.endswith("__init__.py")}
        self.by_suffix: dict[str, list[str]] = defaultdict(list)
        for path in paths:
            parts = module_parts(path)
            for i in range(len(parts)):
                self.by_suffix[".".join(parts[i:])].append(path)

    def module(self, dotted: str, importer: str) -> str | None:
        candidates = self.by_suffix.get(dotted, [])
        if not candidates:
            return None
        if dotted.split(".")[0] in STDLIB:
            return None
        if "." not in dotted:
            # A bare name like "utils" only counts if the file sits at a source
            # root, or next to an importer that is a script (not in a package).
            importer_dir = importer.rsplit("/", 1)[0] if "/" in importer else ""
            sibling_ok = importer_dir not in self.packages
            candidates = [c for c in candidates
                          if len(module_parts(c)) == 1
                          or (module_parts(c)[0] == "src" and len(module_parts(c)) == 2)
                          or (sibling_ok and (c.rsplit("/", 1)[0] if "/" in c else "") == importer_dir)]
            if not candidates:
                return None
        # Prefer the file closest to the repo root (src/pkg/x.py over tests/fixtures/pkg/x.py)
        return min(candidates, key=lambda c: (len(module_parts(c)), c))

    def relative(self, importer: str, level: int, module: str | None) -> list[str]:
        """Dotted parts for `from ..module import x` inside `importer`."""
        package = module_parts(importer)
        if not importer.endswith("__init__.py"):
            package = package[:-1]
        base = package[:len(package) - (level - 1)] if level > 1 else package
        return base + (module.split(".") if module else [])

    def exact(self, parts: list[str]) -> str | None:
        """File whose full dotted path is exactly `parts`."""
        key = ".".join(parts)
        for path in self.by_suffix.get(key, []):
            if module_parts(path) == parts:
                return path
        return None


def build_graph(documents: list[dict]) -> dict:
    """Return the graph as a JSON-ready dict. `documents` are documents.jsonl records."""
    meta = documents[0]["metadata"] if documents else {}
    py_docs = [d for d in documents if d["metadata"].get("language") == "python"
               and d["metadata"]["path"].endswith(".py")]

    files: dict[str, _FileInfo] = {}
    parse_errors: list[str] = []
    for doc in py_docs:
        path = doc["metadata"]["path"]
        try:
            tree = ast.parse(doc["text"])
        except (SyntaxError, ValueError):
            parse_errors.append(path)
            continue
        files[path] = _FileInfo(path, tree, module_parts(path))

    resolver = _Resolver(list(files))
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    edge_keys: set[tuple] = set()
    external: dict[str, list[str]] = {}
    entry_points: list[dict] = []

    def add_edge(source: str, target: str, kind: str, **extra) -> None:
        key = (source, target, kind)
        if source != target and key not in edge_keys:
            edge_keys.add(key)
            edges.append({"source": source, "target": target, "kind": kind, **extra})

    # ---- pass 1: nodes, defines, imports -----------------------------------
    for path, info in files.items():
        tree = info.tree
        lines = max((getattr(n, "end_lineno", 0) or 0) for n in ast.walk(tree)) if tree.body else 0
        nodes[path] = {"id": path, "kind": "module", "path": path, "name": ".".join(info.parts),
                       "start_line": 1, "end_line": lines,
                       "doc": first_paragraph(ast.get_docstring(tree))}

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nid = f"{path}::{node.name}"
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                nodes[nid] = _symbol_node(nid, kind, path, node.name, node)
                info.defs[node.name] = nid
                add_edge(path, nid, "defines")
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            mid = f"{nid}.{item.name}"
                            nodes[mid] = _symbol_node(mid, "function", path, f"{node.name}.{item.name}", item)
                            add_edge(nid, mid, "defines")

        ext: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = resolver.module(alias.name, path)
                    if target:
                        add_edge(path, target, "imports")
                        # "import a.b" binds the name "a", not "a.b": only record a
                        # local name when it really refers to the module itself.
                        if alias.asname or "." not in alias.name:
                            info.imported[alias.asname or alias.name] = ("module", target)
                    else:
                        ext.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = resolver.relative(path, node.level, node.module)
                    mod_path = resolver.exact(base)
                    for alias in node.names:
                        sub = resolver.exact(base + [alias.name])
                        local = alias.asname or alias.name
                        if sub:
                            add_edge(path, sub, "imports")
                            info.imported[local] = ("module", sub)
                        elif mod_path:
                            add_edge(path, mod_path, "imports")
                            info.imported[local] = ("symbol", mod_path, alias.name)
                elif node.module:
                    mod_path = resolver.module(node.module, path)
                    for alias in node.names:
                        local = alias.asname or alias.name
                        sub = resolver.module(f"{node.module}.{alias.name}", path)
                        if sub:
                            add_edge(path, sub, "imports")
                            info.imported[local] = ("module", sub)
                        elif mod_path:
                            add_edge(path, mod_path, "imports")
                            info.imported[local] = ("symbol", mod_path, alias.name)
                    if not mod_path and not any(resolver.module(f"{node.module}.{a.name}", path)
                                                for a in node.names):
                        ext.add(node.module.split(".")[0])
        external[path] = sorted(ext)

        if _has_main_guard(tree):
            entry_points.append({"path": path, "kind": "__main__"})

    # ---- pass 2: inherits and calls ----------------------------------------
    def resolve_name(info: _FileInfo, name: str) -> str | None:
        if name in info.defs:
            return info.defs[name]
        imp = info.imported.get(name)
        if imp and imp[0] == "symbol":
            return f"{imp[1]}::{imp[2]}" if f"{imp[1]}::{imp[2]}" in nodes else imp[1]
        if imp and imp[0] == "module":
            return imp[1]
        return None

    def resolve_attr(info: _FileInfo, expr: ast.Attribute, cls_id: str | None) -> str | None:
        if isinstance(expr.value, ast.Name):
            if expr.value.id in ("self", "cls") and cls_id:
                target = f"{cls_id}.{expr.attr}"
                return target if target in nodes else None
            imp = info.imported.get(expr.value.id)
            if imp and imp[0] == "module":
                target = f"{imp[1]}::{expr.attr}"
                return target if target in nodes else None
        return None

    for path, info in files.items():
        for node in info.tree.body:
            if isinstance(node, ast.ClassDef):
                cid = f"{path}::{node.name}"
                for base in node.bases:
                    if isinstance(base, ast.Subscript):   # Generic[T], Serializer[str]
                        base = base.value
                    target = None
                    if isinstance(base, ast.Name):
                        target = resolve_name(info, base.id)
                    elif isinstance(base, ast.Attribute):
                        target = resolve_attr(info, base, None)
                    if target and nodes.get(target, {}).get("kind") == "class":
                        add_edge(cid, target, "inherits")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _add_calls(f"{cid}.{item.name}", item, info, cid, resolve_name, resolve_attr,
                                   nodes, add_edge)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _add_calls(f"{path}::{node.name}", node, info, None, resolve_name, resolve_attr,
                           nodes, add_edge)

    return {
        "version": GRAPH_VERSION,
        "repo": meta.get("repo"),
        "commit": meta.get("commit"),
        "nodes": list(nodes.values()),
        "edges": edges,
        "external_imports": external,
        "entry_points": entry_points + _console_scripts(documents, resolver, nodes),
        "parse_errors": parse_errors,
    }


def _symbol_node(nid: str, kind: str, path: str, qualname: str, node) -> dict:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        signature = f"class {node.name}({bases})" if bases else f"class {node.name}"
    else:
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        signature = f"{prefix} {node.name}({ast.unparse(node.args)})"
    start = min([d.lineno for d in node.decorator_list] + [node.lineno])
    return {"id": nid, "kind": kind, "path": path, "name": qualname,
            "start_line": start, "end_line": node.end_lineno or start,
            "signature": signature[:200], "doc": first_paragraph(ast.get_docstring(node), 200)}


def _add_calls(func_id, func_node, info, cls_id, resolve_name, resolve_attr, nodes, add_edge) -> None:
    for node in ast.walk(func_node):
        if not isinstance(node, ast.Call):
            continue
        target = None
        if isinstance(node.func, ast.Name):
            target = resolve_name(info, node.func.id)
        elif isinstance(node.func, ast.Attribute):
            target = resolve_attr(info, node.func, cls_id)
        if target and nodes.get(target, {}).get("kind") in ("function", "class"):
            add_edge(func_id, target, "calls", approximate=True)


def _has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            names = [n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)]
            consts = [n.value for n in ast.walk(node.test) if isinstance(n, ast.Constant)]
            if "__name__" in names and "__main__" in consts:
                return True
    return False


def _console_scripts(documents, resolver: _Resolver, nodes: dict) -> list[dict]:
    """[project.scripts] in pyproject.toml, e.g. cei-ask = "cei.generate.ask:main"."""
    for doc in documents:
        if doc["metadata"]["path"] != "pyproject.toml":
            continue
        try:
            import tomllib
            data = tomllib.loads(doc["text"])
        except Exception:  # Python 3.10 has no tomllib; or the file is invalid
            return []
        out = []
        for name, target in (data.get("project", {}).get("scripts", {}) or {}).items():
            module, _, func = str(target).partition(":")
            path = resolver.module(module, "")
            node = f"{path}::{func}" if path and f"{path}::{func}" in nodes else path
            out.append({"path": path, "node": node, "kind": "script", "name": name, "target": target})
        return out
    return []


# ---------------------------------------------------------------------------
# Reading the graph
# ---------------------------------------------------------------------------

class CodeGraph:
    """Convenience queries over graph.json."""

    def __init__(self, data: dict):
        self.data = data
        self.nodes: dict[str, dict] = {n["id"]: n for n in data.get("nodes", [])}
        self.out: dict[str, list[dict]] = defaultdict(list)
        self.into: dict[str, list[dict]] = defaultdict(list)
        for e in data.get("edges", []):
            self.out[e["source"]].append(e)
            self.into[e["target"]].append(e)
        self._by_path: dict[str, list[dict]] = defaultdict(list)
        for n in self.nodes.values():
            if n["kind"] != "module":
                self._by_path[n["path"]].append(n)

    @classmethod
    def load(cls, repo_dir: Path) -> "CodeGraph | None":
        path = repo_dir / "graph.json"
        return cls(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None

    def imports_of(self, path: str) -> list[str]:
        return sorted({e["target"] for e in self.out.get(path, []) if e["kind"] == "imports"})

    def imported_by(self, path: str) -> list[str]:
        return sorted({e["source"] for e in self.into.get(path, []) if e["kind"] == "imports"})

    def symbols_in(self, path: str) -> list[dict]:
        return sorted(self._by_path.get(path, []), key=lambda n: n["start_line"])

    def node_at(self, path: str, line: int) -> dict | None:
        """Innermost class/function in `path` that contains `line`."""
        best = None
        for n in self._by_path.get(path, []):
            if n["start_line"] <= line <= n["end_line"]:
                if best is None or (n["end_line"] - n["start_line"]) < (best["end_line"] - best["start_line"]):
                    best = n
        return best

    def neighbours(self, node_id: str, kinds=("calls", "inherits")) -> list[str]:
        """Nodes this one calls or inherits from, then nodes that call it."""
        out = [e["target"] for e in self.out.get(node_id, []) if e["kind"] in kinds]
        into = [e["source"] for e in self.into.get(node_id, []) if e["kind"] in kinds]
        seen, result = set(), []
        for n in out + into:
            if n not in seen and n in self.nodes:
                seen.add(n)
                result.append(n)
        return result

    def most_imported(self, n: int = 8) -> list[tuple[str, int]]:
        counts = Counter(e["target"] for e in self.data.get("edges", []) if e["kind"] == "imports")
        return counts.most_common(n)

    def folder_dependencies(self) -> dict[tuple[str, str], int]:
        """(folder, folder) -> number of import edges between them."""
        deps: Counter = Counter()
        for e in self.data.get("edges", []):
            if e["kind"] == "imports":
                a, b = _folder(e["source"]), _folder(e["target"])
                if a != b:
                    deps[(a, b)] += 1
        return dict(deps)

    def mermaid_folders(self) -> str:
        """Folder-level dependency diagram, computed from the import edges."""
        deps = self.folder_dependencies()
        folders = sorted({f for pair in deps for f in pair})
        ids = {f: f"f{i}" for i, f in enumerate(folders)}
        lines = ["graph LR"]
        lines += [f'  {ids[f]}["{f or "(root)"}"]' for f in folders]
        lines += [f"  {ids[a]} -->|{n}| {ids[b]}" for (a, b), n in sorted(deps.items())]
        return "\n".join(lines)


def _folder(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def write_graph(repo_dir: Path, documents: list[dict]) -> dict:
    graph = build_graph(documents)
    (repo_dir / "graph.json").write_text(json.dumps(graph, indent=1), encoding="utf-8")
    return graph
