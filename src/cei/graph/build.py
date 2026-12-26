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

GRAPH_VERSION = 3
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

        if _main_guard(tree) is not None or path.endswith("__main__.py"):
            entry_points.append({"path": path, "kind": "__main__"})

    # ---- pass 2: inheritance --------------------------------------------------
    def resolve_name(info: _FileInfo, name: str) -> str | None:
        if name in info.defs:
            return info.defs[name]
        imp = info.imported.get(name)
        if imp and imp[0] == "symbol":
            return f"{imp[1]}::{imp[2]}" if f"{imp[1]}::{imp[2]}" in nodes else imp[1]
        if imp and imp[0] == "module":
            return imp[1]
        return None

    def module_attr(info: _FileInfo, expr: ast.Attribute) -> str | None:
        """pkg_module.name, where pkg_module is an imported module of the repo."""
        if isinstance(expr.value, ast.Name):
            imp = info.imported.get(expr.value.id)
            if imp and imp[0] == "module":
                target = f"{imp[1]}::{expr.attr}"
                return target if target in nodes else None
        return None

    def kind(node_id: str | None) -> str | None:
        return nodes.get(node_id, {}).get("kind") if node_id else None

    bases_of: dict[str, list[str]] = defaultdict(list)
    classes: list[tuple[str, ast.ClassDef, _FileInfo]] = []
    for path, info in files.items():
        for node in info.tree.body:
            if isinstance(node, ast.ClassDef):
                cid = f"{path}::{node.name}"
                classes.append((cid, node, info))
                for base in node.bases:
                    if isinstance(base, ast.Subscript):   # Generic[T], Serializer[str]
                        base = base.value
                    target = None
                    if isinstance(base, ast.Name):
                        target = resolve_name(info, base.id)
                    elif isinstance(base, ast.Attribute):
                        target = module_attr(info, base)
                    if kind(target) == "class":
                        add_edge(cid, target, "inherits")
                        bases_of[cid].append(target)

    resolver_ = _TypeResolver(nodes, bases_of, resolve_name, module_attr, files)
    functions: list[tuple[str, ast.AST, _FileInfo, str | None]] = []
    for path, info in files.items():           # return annotations, before anything uses them
        for node in info.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fid = f"{path}::{node.name}"
                resolver_.returns[fid] = (node.returns, info)
                resolver_.defs[fid] = (node, False)
                functions.append((fid, node, info, None))
            elif isinstance(node, ast.ClassDef):
                cid = f"{path}::{node.name}"
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fid = f"{cid}.{item.name}"
                        resolver_.returns[fid] = (item.returns, info)
                        resolver_.defs[fid] = (item, True)
                        functions.append((fid, item, info, cid))

    # ---- pass 3: types of attributes and parameters, then calls ------------------
    # Two rounds, so that a type passed in as an argument and stored on self
    # (self.lib = lib) reaches the methods that use self.lib.
    for _ in range(2):
        for cid, node, info in classes:
            resolver_.learn_attributes(cid, node, info)
        for fid, node, info, cid in functions:
            _collect_arguments(fid, node, info, cid, resolver_)
    for cid, node, info in classes:
        resolver_.learn_attributes(cid, node, info)

    # what each `if __name__ == "__main__":` block (or __main__.py) starts
    for ep in entry_points:
        info = files[ep["path"]]
        guard = _main_guard(info.tree)
        block = guard.body if guard is not None else [n for n in info.tree.body
                                                      if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                            ast.ClassDef))]
        started = []
        for stmt in block:
            for call in _calls_in(stmt):
                for target in resolver_.callee(call.func, info, {}, None):
                    if resolver_.kind(target) == "function" and target not in started:
                        started.append(target)
        if not started and f"{ep['path']}::main" in nodes:
            started = [f"{ep['path']}::main"]
        ep["calls"] = started
        if started:
            ep["node"] = started[0]
    for fid, node, info, cid in functions:
        _add_calls(fid, node, info, cid, resolver_, add_edge)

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


class _TypeResolver:
    """Best-effort answers to "which classes can this value be?" and "which
    functions can this call reach?", from what the code states:

    - x = SomeClass(...)              x is a SomeClass
    - def f(x: SomeClass)             x is a SomeClass (Optional[X], X | None,
                                      Union[A, B] and aliases like AnyT = Union[A, B])
    - self.attr = SomeClass(...)      in any method: self.attr is a SomeClass
    - x = make() where make() -> SomeClass
    - x = a if c else b, x = a or b   either
    - f(lib=StrategyLibrary(...))     inside f, the parameter lib is a StrategyLibrary
                                      (taken from what callers pass)
    - x.method() / self.attr.method() / SomeClass.method() / super().method(),
      looked up through base classes; a value that can be one of several
      classes calls the method of each

    Types are tuples of class ids (empty: unknown). Anything else (dicts of
    objects, callbacks, decorators) is missed."""

    def __init__(self, nodes, bases_of, resolve_name, module_attr, files):
        self.nodes = nodes
        self.bases_of = bases_of
        self.resolve_name = resolve_name
        self.module_attr = module_attr
        self.attr_types: dict[str, dict[str, tuple]] = defaultdict(dict)
        self.returns: dict[str, tuple] = {}     # function id -> (return annotation, file info)
        self.defs: dict[str, tuple] = {}        # function id -> (ast node, is method)
        self.param_types: dict[str, dict[str, tuple]] = defaultdict(dict)
        # module-level type aliases: (path, name) -> (annotation expr, file info)
        self.aliases: dict[tuple[str, str], tuple] = {}
        for path, info in files.items():
            for n in info.tree.body:
                if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                        and _looks_like_type(n.value):
                    self.aliases[(path, n.targets[0].id)] = (n.value, info)
                elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None \
                        and "TypeAlias" in ast.unparse(n.annotation):
                    self.aliases[(path, n.target.id)] = (n.value, info)

    def kind(self, node_id):
        return self.nodes.get(node_id, {}).get("kind") if node_id else None

    def find_method(self, cls_id: str, name: str, seen: set | None = None) -> str | None:
        seen = seen or set()
        if cls_id in seen:
            return None
        seen.add(cls_id)
        target = f"{cls_id}.{name}"
        if target in self.nodes:
            return target
        for base in self.bases_of.get(cls_id, []):
            found = self.find_method(base, name, seen)
            if found:
                return found
        return None

    def attr_type(self, cls_id: str, attr: str, seen: set | None = None) -> tuple:
        seen = seen or set()
        if cls_id in seen:
            return ()
        seen.add(cls_id)
        if self.attr_types.get(cls_id, {}).get(attr):
            return self.attr_types[cls_id][attr]
        for base in self.bases_of.get(cls_id, []):
            found = self.attr_type(base, attr, seen)
            if found:
                return found
        return ()

    def annotation_types(self, info, ann, depth: int = 0) -> tuple:
        if ann is None or depth > 6:
            return ()
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):   # "SomeClass"
            try:
                ann = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return ()
        if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):    # X | None
            return _union(self.annotation_types(info, ann.left, depth + 1),
                          self.annotation_types(info, ann.right, depth + 1))
        if isinstance(ann, ast.Subscript):
            name = ann.value.id if isinstance(ann.value, ast.Name) else getattr(ann.value, "attr", "")
            if name in ("Optional", "Union"):
                items = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
                return _union(*(self.annotation_types(info, i, depth + 1) for i in items))
            ann = ann.value                                                    # Serializer[str]
        target = None
        if isinstance(ann, ast.Name):
            alias = self._alias(info, ann.id)
            if alias:
                return self.annotation_types(alias[1], alias[0], depth + 1)
            target = self.resolve_name(info, ann.id)
        elif isinstance(ann, ast.Attribute):
            target = self.module_attr(info, ann)
        return (target,) if self.kind(target) == "class" else ()

    def _alias(self, info, name: str):
        if (info.path, name) in self.aliases:
            return self.aliases[(info.path, name)]
        imp = info.imported.get(name)
        if imp and imp[0] == "symbol":
            return self.aliases.get((imp[1], imp[2]))
        return None

    def function_env(self, func, info, cls_id, func_id: str | None = None) -> dict[str, tuple]:
        """Local names whose classes are known, in a function."""
        env: dict[str, tuple] = {}
        args = func.args
        inferred = self.param_types.get(func_id, {}) if func_id else {}
        for a in args.posonlyargs + args.args + args.kwonlyargs:
            t = self.annotation_types(info, a.annotation) or inferred.get(a.arg, ())
            if t:
                env[a.arg] = t
        assigns = sorted((n for n in ast.walk(func) if isinstance(n, (ast.Assign, ast.AnnAssign))),
                         key=lambda n: (n.lineno, n.col_offset))
        for n in assigns:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            t = (self.annotation_types(info, n.annotation) if isinstance(n, ast.AnnAssign) else ()) \
                or (self.value_types(n.value, info, env, cls_id) if n.value is not None else ())
            for target in targets:
                if isinstance(target, ast.Name) and t:
                    env[target.id] = _union(env.get(target.id, ()), t)
        return env

    def learn_attributes(self, cls_id: str, node: ast.ClassDef, info) -> None:
        """self.attr types from every method, and class-level annotations."""
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                t = self.annotation_types(info, item.annotation)
                if t:
                    self.attr_types[cls_id][item.target.id] = t
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            env = self.function_env(item, info, cls_id, f"{cls_id}.{item.name}")
            for n in ast.walk(item):
                if isinstance(n, (ast.Assign, ast.AnnAssign)):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    t = (self.annotation_types(info, n.annotation) if isinstance(n, ast.AnnAssign) else ()) \
                        or (self.value_types(n.value, info, env, cls_id) if n.value is not None else ())
                    for target in targets:
                        if (t and isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                                and target.value.id == "self"):
                            attrs = self.attr_types[cls_id]
                            attrs[target.attr] = _union(attrs.get(target.attr, ()), t)

    def value_types(self, expr, info, env, cls_id) -> tuple:
        if isinstance(expr, ast.Await):
            return self.value_types(expr.value, info, env, cls_id)
        if isinstance(expr, ast.IfExp):
            return _union(self.value_types(expr.body, info, env, cls_id),
                          self.value_types(expr.orelse, info, env, cls_id))
        if isinstance(expr, ast.BoolOp):
            return _union(*(self.value_types(v, info, env, cls_id) for v in expr.values))
        if isinstance(expr, ast.Name):
            if expr.id in ("self", "cls") and cls_id:
                return (cls_id,)
            return env.get(expr.id, ())
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) \
                and expr.value.id == "self" and cls_id:
            return self.attr_type(cls_id, expr.attr)
        if isinstance(expr, ast.Call):
            out: tuple = ()
            for callee in self.callee(expr.func, info, env, cls_id):
                if self.kind(callee) == "class":
                    out = _union(out, (callee,))
                elif self.kind(callee) == "function":
                    ann = self.returns.get(callee)
                    if ann:
                        out = _union(out, self.annotation_types(ann[1], ann[0]))
            return out
        return ()

    def callee(self, func, info, env, cls_id) -> tuple:
        """The functions or classes a call can reach."""
        if isinstance(func, ast.Name):
            target = self.resolve_name(info, func.id)
            return (target,) if target else ()
        if not isinstance(func, ast.Attribute):
            return ()
        base, attr = func.value, func.attr
        if isinstance(base, ast.Call) and isinstance(base.func, ast.Name) and base.func.id == "super" and cls_id:
            for b in self.bases_of.get(cls_id, []):
                found = self.find_method(b, attr)
                if found:
                    return (found,)
            return ()
        found = self.module_attr(info, func)
        if found:
            return (found,)
        classes = self.value_types(base, info, env, cls_id)
        if not classes and isinstance(base, ast.Name):           # SomeClass.static_method()
            named = self.resolve_name(info, base.id)
            classes = (named,) if self.kind(named) == "class" else ()
        return tuple(m for m in (self.find_method(c, attr) for c in classes) if m)

    def record_arguments(self, call: ast.Call, targets: tuple, info, env, cls_id) -> None:
        """Remember the classes of the arguments a call passes, as types of
        the called function's parameters."""
        for target in targets:
            bound = False
            if self.kind(target) == "class":
                target = self.find_method(target, "__init__")
                bound = True
            if not target or target not in self.defs:
                continue
            node, is_method = self.defs[target]
            params = [a.arg for a in node.args.posonlyargs + node.args.args]
            if is_method and (bound or isinstance(call.func, ast.Attribute)) and params[:1] in (["self"], ["cls"]):
                params = params[1:]
            given = list(zip(params, call.args)) + [(k.arg, k.value) for k in call.keywords if k.arg]
            for name, value in given:
                if isinstance(value, ast.Starred):
                    continue
                t = self.value_types(value, info, env, cls_id)
                if t:
                    known = self.param_types[target]
                    known[name] = _union(known.get(name, ()), t)


def _union(*types: tuple) -> tuple:
    out: list[str] = []
    for t in types:
        for c in t:
            if c not in out:
                out.append(c)
    return tuple(out)


def _looks_like_type(expr) -> bool:
    """`Union[A, B]`, `Optional[A]` or `A | B` on the right of a module-level assignment."""
    if isinstance(expr, ast.Subscript):
        name = expr.value.id if isinstance(expr.value, ast.Name) else getattr(expr.value, "attr", "")
        return name in ("Union", "Optional")
    return isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr) \
        and all(isinstance(x, (ast.Name, ast.Attribute, ast.BinOp, ast.Constant)) for x in (expr.left, expr.right))


def _calls_in(func_node) -> list[ast.Call]:
    return sorted((n for n in ast.walk(func_node) if isinstance(n, ast.Call)),
                  key=lambda n: (n.lineno, n.col_offset))


def _collect_arguments(func_id, func_node, info, cls_id, resolver: _TypeResolver) -> None:
    env = resolver.function_env(func_node, info, cls_id, func_id)
    for call in _calls_in(func_node):
        targets = resolver.callee(call.func, info, env, cls_id)
        if targets:
            resolver.record_arguments(call, targets, info, env, cls_id)


def _add_calls(func_id, func_node, info, cls_id, resolver: _TypeResolver, add_edge) -> None:
    """calls edges from one function, in the order the calls appear, each with
    its line. A call on a value that can be one of several classes gets an
    edge to the method of each."""
    env = resolver.function_env(func_node, info, cls_id, func_id)
    for node in _calls_in(func_node):
        for target in resolver.callee(node.func, info, env, cls_id):
            if resolver.kind(target) in ("function", "class"):
                add_edge(func_id, target, "calls", approximate=True, line=node.lineno)


def _main_guard(tree: ast.Module) -> ast.If | None:
    """The `if __name__ == "__main__":` block of a module, if any."""
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            names = [n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)]
            consts = [n.value for n in ast.walk(node.test) if isinstance(n, ast.Constant)]
            if "__name__" in names and "__main__" in consts:
                return node
    return None


def _has_main_guard(tree: ast.Module) -> bool:
    return _main_guard(tree) is not None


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
