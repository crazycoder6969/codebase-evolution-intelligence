"""Offline tests for the ingestion step (no network, no git clone)."""

from pathlib import Path

import pytest

from cei.ingest.github_to_rag import (
    Settings,
    chunk_by_lines,
    chunk_file,
    chunk_markdown,
    chunk_python,
    detect_language,
    parse_github_url,
)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://github.com/psf/requests", ("psf", "requests", None)),
        ("https://github.com/psf/requests.git", ("psf", "requests", None)),
        ("https://github.com/psf/requests/", ("psf", "requests", None)),
        ("git@github.com:psf/requests.git", ("psf", "requests", None)),
        ("https://github.com/pallets/flask/tree/dev", ("pallets", "flask", "dev")),
    ],
)
def test_parse_github_url(url, expected):
    assert parse_github_url(url) == expected


def test_parse_github_url_rejects_other_hosts():
    with pytest.raises(ValueError):
        parse_github_url("https://gitlab.com/a/b")


@pytest.mark.parametrize(
    "name, language",
    [("app.py", "python"), ("README.md", "markdown"), ("Dockerfile", "docker"),
     ("x.unknown", "text"), ("notebook.ipynb", "jupyter")],
)
def test_detect_language(name, language):
    assert detect_language(Path(name)) == language


def test_chunk_python_splits_by_definition():
    src = (
        "import os\n"
        "\n"
        "def foo():\n"
        "    return 1\n"
        "\n"
        "@decorator\n"
        "class Bar:\n"
        "    pass\n"
    )
    chunks = chunk_python(src, Settings())
    assert [c.symbol for c in chunks] == ["module-level", "def foo", "class Bar"]
    # The decorator belongs to the class chunk
    assert chunks[2].start_line == 6
    assert chunks[2].text.startswith("@decorator")


def test_chunk_python_falls_back_on_syntax_error():
    chunks = chunk_python("def broken(:\n    pass\n", Settings())
    assert len(chunks) == 1 and chunks[0].symbol is None


def test_chunk_markdown_splits_by_heading_and_ignores_code_blocks():
    md = "# Title\nintro\n## Usage\n```\n# not a heading\n```\n## API\ntext\n"
    chunks = chunk_markdown(md, Settings())
    assert [c.symbol for c in chunks] == ["Title", "Usage", "API"]


def test_chunk_by_lines_overlap():
    lines = [f"line {i}" for i in range(1, 26)]
    chunks = chunk_by_lines(lines, Settings(max_chunk_lines=10, overlap_lines=2))
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 10), (9, 18), (17, 25)]


def test_chunk_file_respects_char_cap():
    text = "x" * 25
    chunks = chunk_file(text, "text", Settings(max_chunk_chars=10))
    assert all(len(c.text) <= 10 for c in chunks)
    assert "".join(c.text for c in chunks) == text
