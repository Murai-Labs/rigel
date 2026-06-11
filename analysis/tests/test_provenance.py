"""G2.002 — run-provenance writer/validator tests (hermetic; no GPU, no subprocess except git)."""
from __future__ import annotations

import json
import pathlib

import pytest

from rigel_analysis import provenance as prov

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _env() -> prov.Environment:
    return prov.Environment(
        device="Apple M4 Max",
        gpu_cores=40,
        macos_build="25F80",
        xcode_version="Xcode 26.5",
        metal_toolchain="Apple metal version 32023.883 (metalfe-32023.883)",
        msl_language_version=400,
    )


def _manifest() -> prov.RunManifest:
    return prov.RunManifest(
        run_id="phase0-dispatch-smoke-001",
        config_hash="a" * 64,
        code_sha="cec16f5",
        data_hash="b" * 64,
        seed=0,
        environment=_env(),
        created_utc="2026-06-09T00:00:00+00:00",
    )


def test_write_then_validate_roundtrip(tmp_path: pathlib.Path) -> None:
    path = prov.write_manifest(tmp_path, _manifest())
    assert path.name == prov.MANIFEST_NAME
    data = prov.validate_run_dir(tmp_path)
    assert data["run_id"] == "phase0-dispatch-smoke-001"
    assert data["environment"]["gpu_cores"] == 40
    assert data["seed"] == 0  # deterministic seed of 0 must validate


def test_validate_rejects_missing_top_level_identifier(tmp_path: pathlib.Path) -> None:
    bad = _manifest().to_dict()
    del bad["data_hash"]
    (tmp_path / prov.MANIFEST_NAME).write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(prov.ProvenanceError, match="data_hash"):
        prov.validate_run_dir(tmp_path)


def test_validate_rejects_missing_environment_field(tmp_path: pathlib.Path) -> None:
    bad = _manifest().to_dict()
    del bad["environment"]["msl_language_version"]
    (tmp_path / prov.MANIFEST_NAME).write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(prov.ProvenanceError, match="environment.msl_language_version"):
        prov.validate_run_dir(tmp_path)


def test_validate_rejects_missing_manifest(tmp_path: pathlib.Path) -> None:
    with pytest.raises(prov.ProvenanceError, match="missing manifest.json"):
        prov.validate_run_dir(tmp_path)


def test_config_and_data_hashes_deterministic_and_distinct() -> None:
    cfg = {"M": 64, "N": 64, "K": 64, "dtype": "half"}
    assert prov.compute_config_hash(cfg) == prov.compute_config_hash({"K": 64, "N": 64, "M": 64, "dtype": "half"})
    assert prov.compute_config_hash(cfg) != prov.compute_config_hash({**cfg, "K": 128})
    spec = "A=((m+k)%7)*0.1h;B=((k+n)%5)*0.1h;M=N=K=64"
    assert prov.compute_data_hash(spec) == prov.compute_data_hash(spec)
    assert prov.compute_data_hash(spec) != prov.compute_data_hash(spec + ";transpose=1")


def test_config_hash_rejects_missing_file(tmp_path: pathlib.Path) -> None:
    with pytest.raises(prov.ProvenanceError, match="config file not found"):
        prov.compute_config_hash(tmp_path / "does_not_exist.yaml")


def test_environment_rejects_bad_values() -> None:
    with pytest.raises(prov.ProvenanceError, match="gpu_cores"):
        prov.Environment("Apple M4 Max", 0, "25F80", "Xcode 26.5", "metal", 400)


def test_git_code_sha_on_this_repo() -> None:
    # This repo is a git repo; the SHA must be a non-empty hex (optionally '-dirty').
    sha = prov.git_code_sha(REPO_ROOT)
    core = sha.removesuffix("-dirty")
    assert len(core) >= 7 and all(c in "0123456789abcdef" for c in core)
