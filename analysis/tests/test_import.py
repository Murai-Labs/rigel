"""G0.002 — package import + repo-layout smoke test."""
from __future__ import annotations

import pathlib

import rigel_analysis

# Repo root is two levels above analysis/ (analysis/tests/ -> analysis/ -> repo).
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_version_exposed() -> None:
    assert isinstance(rigel_analysis.__version__, str)
    assert rigel_analysis.__version__


def test_repo_layout_present() -> None:
    expected = [
        "harness",
        "kernels",
        "runs",
        "analysis",
    ]
    missing = [p for p in expected if not (REPO_ROOT / p).exists()]
    assert not missing, f"repo layout missing: {missing}"
