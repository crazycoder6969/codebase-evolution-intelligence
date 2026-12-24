"""Tests for the two chunkers: omnichunk (default) and the built-in splitter."""

import pytest

from cei.ingest import github_to_rag as g

SAMPLE = '''import os

CONST = 1


def top(x):
    return x + 1


class Thing:
    def method(self):
        return os.sep
'''


def test_builtin_chunks_are_tagged_and_have_symbols():
    chunks = g.chunk_file(SAMPLE, "python", g.Settings(chunker="builtin"), "pkg/m.py")
    assert chunks
    assert all(c.engine == "builtin" for c in chunks)
    symbols = [c.symbol for c in chunks]
    assert "def top" in symbols
    assert "class Thing" in symbols


def test_builtin_is_the_default():
    assert g.Settings().chunker == "builtin"


def test_omnichunk_chunks_cover_the_file():
    pytest.importorskip("omnichunk")
    chunks = g.chunk_file(SAMPLE, "python", g.Settings(chunker="omnichunk"), "pkg/m.py")
    assert chunks
    assert all(c.engine == "omnichunk" for c in chunks)
    total_lines = SAMPLE.count("\n") + 1
    assert all(1 <= c.start_line <= c.end_line <= total_lines for c in chunks)
    assert any("def top" in c.text for c in chunks)


def test_switch_back_to_builtin_after_omnichunk():
    pytest.importorskip("omnichunk")
    chunks = g.chunk_file(SAMPLE, "python", g.Settings(chunker="builtin"), "pkg/m.py")
    assert all(c.engine == "builtin" for c in chunks)


def test_falls_back_to_builtin_when_omnichunk_fails(monkeypatch):
    def broken(text, path):
        raise RuntimeError("unsupported language")

    monkeypatch.setattr(g, "chunk_with_omnichunk", broken)
    chunks = g.chunk_file(SAMPLE, "python", g.Settings(chunker="omnichunk"), "pkg/m.py")
    assert chunks
    assert all(c.engine == "builtin" for c in chunks)
