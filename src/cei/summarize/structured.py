"""Describe config and data files (YAML, JSON, JSONL, TOML) for their summary cards.

Code files explain themselves through docstrings; config files do not. A card
that only says "config/models.yaml (yaml, 287 lines)" cannot be found by a
question like "which models does this project use?". So for these files the
card lists their keys, and the values of keys that name things (model,
provider, name, ...), which is usually what people ask about.

Large JSON/JSONL/CSV files are marked as data (experiment results, datasets).
Their chunks are long runs of numbers and strings that match almost any
vague question, so retrieval ranks them lower (see cei.retrieve.routed).
"""

from __future__ import annotations

import json
import re

STRUCTURED_LANGUAGES = ("yaml", "json", "toml")
DATA_SUFFIXES = (".jsonl", ".ndjson", ".csv", ".tsv")
DATA_MIN_LINES = 200          # JSON files longer than this are data, not config

# keys whose values name things worth listing
NAMING_KEYS = {"model", "model_name", "model_id", "models", "name", "provider", "backend", "engine",
               "image", "dataset", "datasets", "target", "targets", "target_type", "type", "base_url",
               "pipeline", "model_class", "tokenizer", "embedding_model", "llm", "dependencies"}
REQUIREMENTS = re.compile(r"(^|/)requirements[\w.-]*\.(txt|in)$", re.IGNORECASE)

YAML_KEY = re.compile(r"^(\s*)(?:-\s+)?([A-Za-z0-9_.\-/]+)\s*:(?:\s+(.*?))?\s*$")


def is_data_file(path: str, language: str, lines: int) -> bool:
    return path.lower().endswith(DATA_SUFFIXES) or (language == "json" and lines > DATA_MIN_LINES)


def is_structured(path: str, language: str) -> bool:
    return (language in STRUCTURED_LANGUAGES or path.lower().endswith(DATA_SUFFIXES)
            or bool(REQUIREMENTS.search(path)))


NOUNS = {"model": "models", "models": "models", "model_name": "models", "model_id": "models", "llm": "models",
         "package": "packages", "dependencies": "packages", "provider": "providers", "backend": "backends",
         "dataset": "datasets", "datasets": "datasets"}


def values_line(key: str, vals: list[str], limit: int = 40) -> str:
    """"Values of 'model' (3 models): a, b, c" -- the count helps a model list them all."""
    shown = ", ".join(vals[:limit]) + (f", ... (+{len(vals) - limit})" if len(vals) > limit else "")
    return f"Values of '{key}' ({len(vals)} {NOUNS.get(key, 'distinct')}): {shown}"


def describe_requirements(text: str) -> list[str]:
    packages = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            name = re.split(r"[\s<>=!~;\[@]", line, maxsplit=1)[0]
            if name and name not in packages:
                packages.append(name)
    return [values_line("package", packages)] if packages else []


def _clean(value: str) -> str:
    value = value.split(" #", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def _add(values: dict[str, list[str]], key: str, value) -> None:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        v = str(value).strip()
        if v and len(v) <= 120 and v not in values.setdefault(key, []) and len(values[key]) < 40:
            values[key].append(v)
    elif isinstance(value, list):
        for item in value[:40]:
            if isinstance(item, (str, int, float)):
                _add(values, key, item)


def describe_yaml(text: str) -> tuple[list[str], dict[str, list[str]]]:
    """(outline lines, values of naming keys), without needing PyYAML."""
    outline: list[tuple[str, list[str]]] = []
    values: dict[str, list[str]] = {}
    child_indent: int | None = None
    in_block_scalar = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if in_block_scalar is not None:
            if indent > in_block_scalar:
                continue                      # inside a "key: |" text block
            in_block_scalar = None
        m = YAML_KEY.match(line)
        if not m:
            continue
        key, value = m.group(2), _clean(m.group(3) or "")
        if value in ("|", ">", "|-", ">-", "|+", ">+"):
            in_block_scalar = indent
            value = ""
        if indent == 0:
            outline.append((key, []))
            child_indent = None
        elif outline:
            if child_indent is None:
                child_indent = indent
            if indent == child_indent:
                outline[-1][1].append(key)
        if key.lower() in NAMING_KEYS and value and not value.startswith(("{", "&", "*")):
            if value.startswith("[") and value.endswith("]"):
                for v in value[1:-1].split(","):
                    _add(values, key.lower(), _clean(v))
            else:
                _add(values, key.lower(), value)
    return [_keys_line(k, kids) for k, kids in outline[:30]], values


def _keys_line(key: str, children: list[str]) -> str:
    if not children:
        return key
    shown = ", ".join(children[:15]) + (f", ... (+{len(children) - 15})" if len(children) > 15 else "")
    return f"{key} ({shown})"


def _walk(obj, values: dict[str, list[str]], depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in NAMING_KEYS:
                _add(values, str(k).lower(), v)
            _walk(v, values, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:200]:
            _walk(item, values, depth + 1)


def _shape(obj) -> list[str]:
    if isinstance(obj, dict):
        lines = []
        for k, v in list(obj.items())[:30]:
            if isinstance(v, dict):
                lines.append(_keys_line(str(k), [str(x) for x in v]))
            elif isinstance(v, list):
                inner = _item_keys(v)
                lines.append(f"{k} (list of {len(v)}" + (f", items with: {', '.join(inner[:12])}" if inner else "")
                             + ")")
            else:
                lines.append(str(k))
        return lines
    if isinstance(obj, list):
        keys = _item_keys(obj)
        return [f"list of {len(obj)} items" + (f" with keys: {', '.join(keys[:20])}" if keys else "")]
    return []


def _item_keys(items: list) -> list[str]:
    keys: list[str] = []
    for item in items[:50]:
        if isinstance(item, dict):
            keys += [str(k) for k in item if str(k) not in keys]
    return keys


def describe_json(text: str, jsonl: bool = False) -> tuple[list[str], dict[str, list[str]]]:
    values: dict[str, list[str]] = {}
    if jsonl:
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    return [], {}
        _walk(rows, values)
        return _shape(rows), values
    try:
        data = json.loads(text)
    except ValueError:
        return [], {}
    _walk(data, values)
    return _shape(data), values


def describe_toml(text: str) -> tuple[list[str], dict[str, list[str]]]:
    try:
        import tomllib
        data = tomllib.loads(text)
    except Exception:  # Python 3.10, or invalid TOML: list the [sections]
        return re.findall(r"^\[+([^\]]+)\]+", text, re.MULTILINE)[:30], {}
    values: dict[str, list[str]] = {}
    _walk(data, values)
    return _shape(data), values


def describe(path: str, language: str, text: str) -> list[str]:
    """Card lines for a config or data file ([] if it cannot be read)."""
    lower = path.lower()
    if REQUIREMENTS.search(path):
        return describe_requirements(text)
    if lower.endswith((".jsonl", ".ndjson")):
        outline, values = describe_json(text, jsonl=True)
    elif lower.endswith((".csv", ".tsv")):
        header = text.splitlines()[0] if text.strip() else ""
        sep = "\t" if lower.endswith(".tsv") else ","
        return [f"Columns: {', '.join(c.strip() for c in header.split(sep)[:30])}",
                f"Rows: {max(0, text.count(chr(10)) - 1)}"] if header else []
    elif language == "json":
        outline, values = describe_json(text)
    elif language == "yaml":
        outline, values = describe_yaml(text)
    elif language == "toml":
        outline, values = describe_toml(text)
    else:
        return []
    lines = []
    if outline:
        lines.append("Keys: " + "; ".join(outline))
    for key, vals in sorted(values.items(), key=lambda kv: (kv[0] not in ("model", "models"), kv[0])):
        lines.append(values_line(key, vals))
    return lines
