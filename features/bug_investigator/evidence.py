"""Evidence and candidate types for the bug investigator.

Interfaces only. A candidate is a lead to check, never a verdict on the cause.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Evidence:
    kind: str            # e.g. "commit message", "function body changed", "test changed"
    detail: str          # short human-readable description
    commit: str | None = None


@dataclass
class Candidate:
    commit: str
    summary: str
    evidence: list[Evidence] = field(default_factory=list)
    confidence: str = "low"   # "low" | "medium" | "high": how strongly the evidence points here


def investigate(repo_path: Path, function: str, symptom: str) -> list[Candidate]:
    """Return ranked candidate commits for a wrong-behaviour symptom."""
    raise NotImplementedError("Needs git history from the main project first.")
