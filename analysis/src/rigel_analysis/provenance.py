"""Run-provenance writer and validator (TASK G2.002).

Every measured run records, before it starts, the five
provenance identifier categories — **config hash, code SHA, data hash, seed, environment** — and
no result is citable without all of them. `validate_run_dir` is the gate: a run directory whose
`manifest.json` is missing any identifier is rejected, so incomplete results cannot silently flow
into the paper.

This module is deliberately I/O-light and dependency-free so it is unit-testable without a GPU or
the Metal toolchain. `capture_environment` is the only macOS/subprocess-dependent entry point and
is never exercised by the hermetic tests.
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

MANIFEST_NAME = "manifest.json"

# Environment sub-fields of the provenance record (the "environment" identifier expanded).
REQUIRED_ENV_FIELDS = (
    "device",
    "gpu_cores",
    "macos_build",
    "xcode_version",
    "metal_toolchain",
    "msl_language_version",
)


class ProvenanceError(Exception):
    """Raised when provenance cannot be produced or a run directory fails validation."""


@dataclasses.dataclass(frozen=True)
class Environment:
    """The expanded `environment` provenance identifier."""

    device: str
    gpu_cores: int
    macos_build: str
    xcode_version: str
    metal_toolchain: str
    msl_language_version: int

    def __post_init__(self) -> None:
        if not self.device:
            raise ProvenanceError("Environment.device must be non-empty")
        if self.gpu_cores <= 0:
            raise ProvenanceError(f"Environment.gpu_cores must be positive, got {self.gpu_cores}")
        if self.msl_language_version <= 0:
            raise ProvenanceError(
                f"Environment.msl_language_version must be positive, got {self.msl_language_version}"
            )


@dataclasses.dataclass(frozen=True)
class RunManifest:
    """The five provenance identifiers plus run id and creation timestamp.

    `config_hash`, `code_sha`, and `data_hash` are opaque hex digests; `seed` is the RNG/input
    seed (use a fixed value for deterministic input-generation, never omit it).
    """

    run_id: str
    config_hash: str
    code_sha: str
    data_hash: str
    seed: int
    environment: Environment
    created_utc: str

    def __post_init__(self) -> None:
        for field_name in ("run_id", "config_hash", "code_sha", "data_hash", "created_utc"):
            if not getattr(self, field_name):
                raise ProvenanceError(f"RunManifest.{field_name} must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --- hashing helpers -------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Hash text using a fixed UTF-8 encoding (stable across platforms)."""
    return sha256_bytes(text.encode("utf-8"))


def compute_config_hash(config: str | Path | Mapping[str, Any]) -> str:
    """Hash a sweep config given either as a file path or an in-memory mapping.

    Mappings are serialized with sorted keys so logically-identical configs hash identically.
    """
    if isinstance(config, Mapping):
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
        return sha256_text(canonical)
    path = Path(config)
    if not path.is_file():
        raise ProvenanceError(f"config file not found: {path}")
    return sha256_bytes(path.read_bytes())


def compute_data_hash(input_spec: str) -> str:
    """Hash the input-generation spec.

    RIGEL generates GEMM inputs deterministically from a formula (no external dataset), so the
    'data hash' is the hash of the formula/spec string plus shape — e.g.
    "A=((m+k)%7)*0.1h;B=((k+n)%5)*0.1h;M=N=K=64". This makes the inputs reproducible and pins
    them to the manifest.
    """
    if not input_spec:
        raise ProvenanceError("input_spec must be non-empty")
    return sha256_text(input_spec)


# --- git code SHA ----------------------------------------------------------------------------

def git_code_sha(repo: str | Path) -> str:
    """Return the repo HEAD commit, suffixed with '-dirty' if the worktree has uncommitted changes."""
    repo = Path(repo)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head.returncode != 0:
        raise ProvenanceError(f"not a git repo or git unavailable at {repo}: {head.stderr.strip()}")
    sha = head.stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
    )
    dirty = bool(status.stdout.strip())
    return f"{sha}-dirty" if dirty else sha


# --- environment capture (macOS / subprocess; not exercised by hermetic tests) ---------------

def _run(cmd: list[str], *, stdin: str | None = None) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, input=stdin)
    if proc.returncode != 0:
        raise ProvenanceError(f"command failed ({' '.join(cmd)}): {proc.stderr.strip()}")
    return proc.stdout


def _parse_gpu_cores(sp_displays: str) -> int:
    for line in sp_displays.splitlines():
        if "Total Number of Cores" in line:
            return int(line.split(":", 1)[1].strip())
    raise ProvenanceError("could not parse GPU core count from system_profiler output")


def capture_environment(msl_language_version: int) -> Environment:
    """Capture the live macOS/Metal environment.

    `msl_language_version` is supplied by the caller because it is determined by a compile probe
    (it is recorded in the Phase 0 capability run, e.g. 400 for Metal 4.0), not cheaply queryable.
    """
    macos_build = _run(["sw_vers", "-buildVersion"]).strip()
    xcode_version = _run(["xcodebuild", "-version"]).splitlines()[0].strip()
    metal_toolchain = _run(["xcrun", "--sdk", "macosx", "metal", "--version"]).splitlines()[0].strip()
    sp = _run(["system_profiler", "SPDisplaysDataType"])
    gpu_cores = _parse_gpu_cores(sp)
    device = "unknown"
    for line in sp.splitlines():
        if "Chipset Model" in line:
            device = line.split(":", 1)[1].strip()
            break
    return Environment(
        device=device,
        gpu_cores=gpu_cores,
        macos_build=macos_build,
        xcode_version=xcode_version,
        metal_toolchain=metal_toolchain,
        msl_language_version=msl_language_version,
    )


# --- manifest write / validate ---------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def build_manifest(
    *,
    run_id: str,
    config: str | Path | Mapping[str, Any],
    input_spec: str,
    seed: int,
    repo: str | Path,
    environment: Environment,
    created_utc: str | None = None,
) -> RunManifest:
    """Assemble a fully-populated manifest. Raises ProvenanceError if any source is unavailable."""
    return RunManifest(
        run_id=run_id,
        config_hash=compute_config_hash(config),
        code_sha=git_code_sha(repo),
        data_hash=compute_data_hash(input_spec),
        seed=seed,
        environment=environment,
        created_utc=created_utc or _utc_now_iso(),
    )


def write_manifest(run_dir: str | Path, manifest: RunManifest) -> Path:
    """Write `manifest.json` into `run_dir` (created if absent) and return its path."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def validate_run_dir(run_dir: str | Path) -> dict[str, Any]:
    """Validate a run directory's manifest. Returns the manifest dict, or raises ProvenanceError.

    The gate: a run dir is citable only if `manifest.json` exists and every provenance identifier
    (config_hash, code_sha, data_hash, seed, environment{...}) is present and non-empty.
    """
    run_dir = Path(run_dir)
    path = run_dir / MANIFEST_NAME
    if not path.is_file():
        raise ProvenanceError(f"missing {MANIFEST_NAME} in {run_dir}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProvenanceError(f"{path} is not valid JSON: {exc}") from exc

    missing: list[str] = []
    for key in ("run_id", "config_hash", "code_sha", "data_hash", "environment"):
        if key not in data or data[key] in (None, "", []):
            missing.append(key)
    # seed is required but seed=0 is valid (deterministic input-gen): reject only when absent/None.
    if data.get("seed") is None:
        missing.append("seed")

    env = data.get("environment")
    if not isinstance(env, dict):
        missing.append("environment(object)")
    else:
        for env_key in REQUIRED_ENV_FIELDS:
            if env_key not in env or env[env_key] in (None, "", []):
                missing.append(f"environment.{env_key}")

    if missing:
        raise ProvenanceError(f"{path} missing/empty provenance fields: {missing}")
    return data
