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
    missing = [name for name in refs if not os.path.exists(os.path.join(base, name))]
    status = "INCOMPLETE" if missing else "BASELINE"
    return {
        "format": "onnx", "status": status, "bytes": size,
        "proof": {
            "kind": "onnx-heuristic",
            "external_files": refs,
            "missing_external": missing,
            "note": "external-data references found by byte scan, not protobuf parse",
        },
    }


def digest(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    return f"sha256:{hasher.hexdigest()}"
