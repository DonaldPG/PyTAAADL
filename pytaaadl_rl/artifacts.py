"""Canonical run identity, manifests, locking, and atomic artifact IO."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from typing import Any, Iterator, Mapping

import torch

from .config import ConfigError, ExperimentConfig, config_dict

SCHEMA_VERSION = 1
RUN_ID_LENGTH = 16
LOCAL_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M"


class ArtifactError(RuntimeError):
    """A run artifact operation is unsafe or impossible."""


def local_timestamp() -> str:
    return datetime.now().astimezone().strftime(LOCAL_TIMESTAMP_FORMAT)


def make_output_directory(path: str | Path) -> Path:
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=True)
    destination.chmod(0o755)
    return destination


def make_output_file_readable(path: str | Path) -> None:
    Path(path).chmod(0o644)


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def file_sha256(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_identity(repository: Path | None = None) -> tuple[str, bool]:
    root = Path(repository or Path.cwd())
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        return commit, dirty
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown", True


def git_revision(ref: str, repository: Path | None = None) -> str:
    """Resolve a local Git ref without mutating branch state."""
    root = Path(repository or Path.cwd())
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", ref],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def source_tree_hash(repository: Path | None = None) -> str:
    """Hash tracked content plus relevant untracked package/test/config files."""
    root = Path(repository or Path.cwd()).resolve()
    try:
        output = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        output = [
            str(path.relative_to(root))
            for pattern in ("*.py", "*.toml")
            for path in root.rglob(pattern)
            if ".git" not in path.parts and ".venv" not in path.parts
        ]
    selected = []
    for relative in sorted(set(output)):
        path = root / relative
        suffix = path.suffix.lower()
        relevant_untracked = relative.startswith(("pytaaadl_rl/", "tests/", "config/", "configs/"))
        tracked = _is_tracked(root, relative)
        if path.is_file() and (tracked or (relevant_untracked and suffix in {".py", ".toml"})):
            selected.append((relative, path))
    digest = sha256()
    for relative, path in selected:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _is_tracked(root: Path, relative: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", relative],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def environment_metadata() -> dict[str, str]:
    import numpy as np
    import pandas as pd

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": sys.platform,
    }


def canonical_run_identity(
    config: ExperimentConfig,
    input_hashes: Mapping[str, str],
    *,
    repository: Path | None = None,
) -> dict[str, Any]:
    commit, dirty = git_identity(repository)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "resolved_config": config_dict(config),
        "input_hashes": dict(sorted(input_hashes.items())),
        "git_commit": commit,
        "source_tree_hash": source_tree_hash(repository),
    }
    payload["run_id"] = sha256(canonical_json(payload)).hexdigest()[:RUN_ID_LENGTH]
    payload["git_dirty"] = dirty
    return payload


@dataclass(slots=True)
class RunManifest:
    schema_version: int
    run_id: str
    resolved_config: dict[str, Any]
    input_hashes: dict[str, str]
    git_commit: str
    git_dirty: bool
    source_tree_hash: str
    software_status: str = "created"
    economic_assessment: str = "not_assessed"
    split: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)
    universe_label: str = "CURRENT_SYMBOL_LIST_UNIVERSE"
    limitation: str = "Current symbol list may contain survivorship bias."
    created_at: str = field(
        default_factory=local_timestamp
    )
    updated_at: str = ""
    error: str | None = None

    def __post_init__(self) -> None:
        if self.software_status not in {"created", "running", "completed", "failed"}:
            raise ValueError("invalid software_status")
        if self.economic_assessment not in {
            "not_assessed",
            "inconclusive",
            "human_review_required",
        }:
            raise ValueError("invalid economic_assessment")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def atomic_write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    encoded = json.dumps(
        value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    atomic_write_bytes(path, encoded + b"\n")


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_event(run_dir: str | Path, event: Mapping[str, Any]) -> None:
    payload = dict(event)
    payload.setdefault("timestamp", local_timestamp())
    with (Path(run_dir) / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(canonical_json(payload).decode("utf-8") + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def save_manifest(run_dir: str | Path, manifest: RunManifest) -> None:
    manifest.updated_at = local_timestamp()
    atomic_write_json(Path(run_dir) / "manifest.json", manifest.to_dict())


def load_manifest(run_dir: str | Path) -> RunManifest:
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        raise ArtifactError(f"manifest not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return RunManifest(**value)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ArtifactError(f"invalid manifest {path}: {exc}") from exc


def new_run(
    config: ExperimentConfig,
    input_hashes: Mapping[str, str],
    *,
    repository: Path | None = None,
    resume: str | None = None,
    recover_lock: bool = False,
    recover_failed: bool = False,
) -> tuple[Path, RunManifest]:
    identity = canonical_run_identity(config, input_hashes, repository=repository)
    run_id = str(identity["run_id"])
    root = config.artifacts.root
    make_output_directory(root)
    if resume is not None:
        if resume != run_id:
            raise ArtifactError("resume run ID is incompatible with the resolved config")
        run_dir = root / run_id
        manifest = load_manifest(run_dir)
        if manifest.software_status != "running":
            raise ArtifactError("resume requires a run with software_status=running")
        make_output_directory(run_dir)
        return run_dir, manifest
    run_dir = root / run_id
    try:
        make_output_directory(run_dir)
    except FileExistsError:
        if recover_failed:
            existing = load_manifest(run_dir)
            if existing.software_status != "failed":
                raise ArtifactError("--recover-failed requires a failed run")
            if existing.checkpoints or list((run_dir / "checkpoints").glob("*.pt")):
                raise ArtifactError("failed runs with checkpoints cannot be recovered")
            for child in run_dir.iterdir():
                if child.is_file():
                    child.unlink()
                elif child.is_dir():
                    for nested in child.iterdir():
                        nested.unlink()
                    child.rmdir()
            run_dir.rmdir()
            make_output_directory(run_dir)
        elif recover_lock and (run_dir / ".lock.json").exists():
            stale = json.loads((run_dir / ".lock.json").read_text(encoding="utf-8"))
            if _process_alive(int(stale["pid"])):
                raise ArtifactError("refusing to recover an active run lock")
            existing = load_manifest(run_dir)
            if existing.software_status != "running":
                raise ArtifactError("stale-lock recovery requires a running manifest")
            (run_dir / ".lock.json").unlink()
            return run_dir, existing
        else:
            raise ArtifactError(f"duplicate run ID already exists: {run_id}")
    manifest = RunManifest(
        schema_version=int(identity["schema_version"]),
        run_id=run_id,
        resolved_config=config_dict(config),
        input_hashes=dict(input_hashes),
        git_commit=str(identity["git_commit"]),
        git_dirty=bool(identity["git_dirty"]),
        source_tree_hash=str(identity["source_tree_hash"]),
        seeds=list(config.training.seeds),
        environment=environment_metadata(),
    )
    for directory in ("checkpoints", "metrics"):
        make_output_directory(run_dir / directory)
    (run_dir / "events.jsonl").touch()
    save_manifest(run_dir, manifest)
    return run_dir, manifest


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


@contextmanager
def run_lock(
    run_dir: str | Path,
    *,
    recover_stale: bool = False,
) -> Iterator[None]:
    directory = Path(run_dir)
    lock = directory / ".lock.json"
    try:
        lock_fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        try:
            stale = json.loads(lock.read_text(encoding="utf-8"))
            alive = _process_alive(int(stale["pid"]))
        except (ValueError, KeyError, json.JSONDecodeError):
            alive = True
        if alive or not recover_stale:
            raise ArtifactError("run is locked by another process; use --recover-lock")
        lock.unlink()
        lock_fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(lock_fd, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "pid": os.getpid(),
                "created_at": local_timestamp(),
            },
            stream,
        )
        stream.flush()
        os.fsync(stream.fileno())
    try:
        yield
    finally:
        if lock.exists():
            lock.unlink()


def atomic_torch_save(payload: Mapping[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
