"""The main package must not depend on the experimental features folder.

This keeps `features/` safe to delete without breaking the RAG.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_PACKAGE = ROOT / "src" / "cei"
IMPORTS_FEATURES = re.compile(r"^\s*(from|import)\s+(cei\.)?features\b", re.MULTILINE)


def test_main_package_never_imports_features():
    offenders = [
        str(p.relative_to(ROOT))
        for p in MAIN_PACKAGE.rglob("*.py")
        if IMPORTS_FEATURES.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == [], f"main package must not import features: {offenders}"
