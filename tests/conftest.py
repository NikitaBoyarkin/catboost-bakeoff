"""Shared fixtures: the committed reference is the truth source for README claims."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE = REPO_ROOT / "reference" / "metrics_reference.json"


@pytest.fixture(scope="session")
def reference() -> dict:
    assert REFERENCE.exists(), (
        f"{REFERENCE} is missing. The README test binds claims to it; regenerate "
        "deliberately with `uv run python run.py --write-reference`."
    )
    return json.loads(REFERENCE.read_text(encoding="utf-8"))
