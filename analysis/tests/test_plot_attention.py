"""Smoke test for the RQ11 attention figure (skips without matplotlib or CSVs)."""
from __future__ import annotations
from pathlib import Path
import pytest
pytest.importorskip("matplotlib", reason="plot extra not installed")
from rigel_analysis import plot_attention  # noqa: E402
RUN = Path(__file__).resolve().parents[2] / "runs" / "phase3-attention-001"


@pytest.mark.skipif(not (list(RUN.glob("attn_*.csv")) if RUN.exists() else []), reason="attn CSVs absent")
def test_attention_figure(tmp_path: Path) -> None:
    import shutil
    for f in RUN.glob("attn_*.csv"): shutil.copy(f, tmp_path / f.name)
    out = plot_attention.render_all(tmp_path)
    assert out[0].exists()


@pytest.mark.skipif(not (RUN / "attn_8192.csv").exists(), reason="attn CSV absent")
def test_no_flash_variant_beats_decomposed() -> None:
    # The honest result: decomposed wins; split-K improves on the non-split matrix-unit flash.
    d = plot_attention._load(RUN)[8192]
    assert d["flash_splitk"] < d["flash_mma"]                # split-K parallelism helps
    for v in ("flash_splitk", "flash_mma", "flash_fused"):
        assert d[v] > d["decomposed_attn"]                  # none beats decomposed at S=8192
