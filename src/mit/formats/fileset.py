"""Generic fileset adapter: manifest of (path, size, sha256), digest over the
canonical manifest. Used for ComfyUI trees, ONNX bundles and any artifact
without a structural format."""

from __future__ import annotations

import hashlib
import json
import os

EXCLUDE_DIRS = {"__pycache__", ".git", ".cache", ".ipynb_checkpoints", "node_modules"}
EXCLUDE_SUFFIXES = (".pyc",)
CHUNK = 8 * 1024 * 1024


def _sha256(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    return hasher.hexdigest()


def manifest(root: str) -> list[dict]:
    root = os.path.abspath(root)
    files: list[dict] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for name in filenames:
            if name.endswith(EXCLUDE_SUFFIXES):
                continue
            full = os.path.join(dirpath, name)
            if os.path.islink(full) and not os.path.exists(full):
                continue  # broken symlink
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            try:
                size = os.path.getsize(full)
                digest = _sha256(full)
            except OSError:
                continue
            files.append({"path": rel, "size": size, "sha256": digest})
    files.sort(key=lambda item: item["path"])
    return files


def digest(root: str) -> str:
    canonical = json.dumps(manifest(root), sort_keys=True, separators=(",", ":"))
    return "manifest:sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def inspect(root: str) -> dict:
    files = manifest(root)
    total = sum(item["size"] for item in files)
    return {
        "format": "fileset",
        "status": "NO_WEIGHTS" if not files else "BASELINE",
        "bytes": total,
        "proof": {"kind": "fileset", "files": files, "file_count": len(files)},
    }
