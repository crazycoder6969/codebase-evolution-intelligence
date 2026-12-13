"""Snapshots of a project's structure at one commit.

Interfaces only. Implementation needs git history from the main project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModuleInfo:
    path: str                                   # e.g. "src/app/service.py"
    functions: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)  # modules this file imports


@dataclass
class Snapshot:
    commit: str
    date: str
    modules: dict[str, ModuleInfo] = field(default_factory=dict)  # keyed by path


def build_snapshot(repo_path: Path, commit: str) -> Snapshot:
    """Parse every Python file at `commit` and record its structure."""
    raise NotImplementedError("Needs git history from the main project first.")
