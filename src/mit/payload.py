"""Payload hashing: SHA-256 over the weight-file bytes.

`weightprobe hash` is a *structural* attestation. It fingerprints the layout —
file names, tensor headers, shapes, offsets — not the tensor payload. Flip a
byte inside a safetensors file and the structural digest does not change, so a
structural digest cannot prove the weights themselves are unmodified.

This module closes that gap: a plain SHA-256 over every weight file, recorded
per relative path, so a baseline can answer "are these the same bytes".
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

WEIGHT_SUFFIXES = {".safetensors", ".gguf", ".onnx", ".onnx_data", ".bin", ".pt", ".pth", ".ckpt"}
CHUNK = 4 * 1024 * 1024


def weight_files(root: str) -> list[Path]:
    """Every weight file under root, sorted.

    Symlinks are followed, not skipped: HuggingFace snapshots are symlinks into
    ``../../blobs/<sha>``, so skipping them would hash nothing on a real cache.
    Directory symlinks are not descended into (``followlinks=False``), which
    keeps the walk cycle-safe. Broken symlinks are ignored.
    """
    root_path = Path(os.path.expanduser(root))
    if root_path.is_file():
        return [root_path]
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__"}]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() in WEIGHT_SUFFIXES and path.is_file():
                found.append(path)
    return sorted(found)


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files(root: str) -> dict[str, str]:
    """Map relative POSIX path → SHA-256 of the file bytes."""
    root_path = Path(os.path.expanduser(root))
    if root_path.is_file():
        return {root_path.name: hash_file(root_path)}
    return {path.relative_to(root_path).as_posix(): hash_file(path) for path in weight_files(root)}


def digest(files: dict[str, str]) -> str:
    """One digest over the sorted (path, file-hash) pairs."""
    combined = hashlib.sha256()
    for rel in sorted(files):
        combined.update(rel.encode("utf-8"))
        combined.update(b"\0")
        combined.update(files[rel].encode("utf-8"))
        combined.update(b"\0")
    return combined.hexdigest()


def compare(recorded: dict[str, str], live: dict[str, str]) -> tuple[bool, dict]:
    """Return (ok, changes) with added / removed / modified files."""
    added = sorted(set(live) - set(recorded))
    removed = sorted(set(recorded) - set(live))
    modified = sorted(key for key in set(recorded) & set(live) if recorded[key] != live[key])
    ok = not (added or removed or modified)
    return ok, {"added": added, "removed": removed, "modified": modified}
