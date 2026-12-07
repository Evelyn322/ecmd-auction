"""JSON output and content hashes."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


class ArtifactError(RuntimeError):
    """Base class for integrity and state errors."""


class ArtifactIntegrityError(ArtifactError):
    """A sealed artifact is missing, malformed, or hash-inconsistent."""


def _check_finite(value: Any, label: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ArtifactIntegrityError(f"nonfinite number at {label}")
    if isinstance(value, dict):
        for key, child in value.items():
            _check_finite(child, f"{label}.{key}")
    if isinstance(value, list):
        for index, child in enumerate(value):
            _check_finite(child, f"{label}[{index}]")


def canonical_bytes(value: Any) -> bytes:
    _check_finite(value)
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ArtifactIntegrityError(f"cannot canonicalize value: {exc}") from exc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise ArtifactIntegrityError(f"cannot hash file {path}: {exc}") from exc
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    """Durably replace one JSON file without exposing a partial document."""
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
