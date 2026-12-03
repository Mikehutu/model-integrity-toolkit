"""ONNX adapter: heuristic external-data check + file digest.

This is intentionally a heuristic: it scans the graph bytes for external-data
locations instead of parsing the protobuf, so it cannot validate graph
semantics. It can, however, answer the question that matters for integrity —
"is every weight file this graph references actually present?" — and it records
that it is a heuristic in the proof.
"""

from __future__ import annotations

import hashlib
import os
import re

CHUNK = 8 * 1024 * 1024
SCAN_LIMIT = 8 * 1024 * 1024
_LOCATION = re.compile(rb"location[:=]([A-Za-z0-9_./\\-]{1,200})")
_DATA_SUFFIX = re.compile(rb"([A-Za-z0-9_./\\-]{1,200}\.onnx_data)")


def _references(path: str) -> list[str]:
    with open(path, "rb") as handle:
        head = handle.read(SCAN_LIMIT)
    names: list[str] = []
    for match in _LOCATION.finditer(head):
        names.append(match.group(1).decode("utf-8", "replace"))
    for match in _DATA_SUFFIX.finditer(head):
        names.append(match.group(1).decode("utf-8", "replace"))
    cleaned = []
    for name in names:
        name = name.replace("\\", "/").lstrip("/")
        if name and name not in cleaned:
            cleaned.append(name)
    return cleaned


def _safe_external_path(base: str, name: str) -> str | None:
    """Resolve ``name`` relative to ``base``, rejecting traversal outside ``base``."""
    base_real = os.path.realpath(base)
    candidate = os.path.realpath(os.path.join(base_real, name))
    try:
        if os.path.commonpath([base_real, candidate]) != base_real:
            return None
    except ValueError:
        return None
    return candidate


def inspect(path: str) -> dict:
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return {
            "format": "onnx", "status": "INCOMPLETE", "bytes": 0,
            "proof": {"kind": "onnx-heuristic", "reason": f"missing or unreadable: {exc}"},
        }
    if size == 0:
        return {
            "format": "onnx", "status": "INCOMPLETE", "bytes": 0,
            "proof": {"kind": "onnx-heuristic", "reason": "empty file"},
        }
    try:
        refs = _references(path)
    except OSError as exc:
        return {
            "format": "onnx", "status": "INCOMPLETE", "bytes": size,
            "proof": {"kind": "onnx-heuristic", "reason": f"unreadable: {exc}"},
        }

    base = os.path.dirname(os.path.abspath(path))
    unsafe: list[str] = []
    missing: list[str] = []
    for name in refs:
        resolved = _safe_external_path(base, name)
        if resolved is None:
            unsafe.append(name)
        elif not os.path.isfile(resolved):
            missing.append(name)
    status = "INCOMPLETE" if (missing or unsafe) else "BASELINE"
    return {
        "format": "onnx", "status": status, "bytes": size,
        "proof": {
            "kind": "onnx-heuristic",
            "external_files": refs,
            "missing_external": missing,
            "unsafe_external": unsafe,
            "note": "external-data references found by byte scan, not protobuf parse",
        },
    }


def digest(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    base = os.path.dirname(os.path.abspath(path))
    for name in sorted(_references(path)):
        resolved = _safe_external_path(base, name)
        if resolved is not None and os.path.isfile(resolved):
            hasher.update(b"\0external:")
            hasher.update(name.encode("utf-8"))
            hasher.update(b"\0")
            with open(resolved, "rb") as ext_handle:
                for block in iter(lambda: ext_handle.read(CHUNK), b""):
                    hasher.update(block)
    return f"sha256:{hasher.hexdigest()}"
