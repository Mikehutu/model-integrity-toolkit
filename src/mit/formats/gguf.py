"""GGUF adapter: completeness from the 24-byte header, identity from the file.

GGUF has no shard index; the header states the tensor count, so "has tensors"
is the completeness proof, and the file SHA-256 is the identity. Payloads are
never read for completeness — only for the digest.
"""

from __future__ import annotations

import hashlib
import os
import struct

MAGIC = b"GGUF"
HEADER = 24
CHUNK = 8 * 1024 * 1024


def inspect(path: str) -> dict:
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return {
            "format": "gguf", "status": "INCOMPLETE", "bytes": 0,
            "proof": {"kind": "gguf-header", "reason": f"missing or unreadable: {exc}"},
        }
    try:
        with open(path, "rb") as handle:
            head = handle.read(HEADER)
    except OSError as exc:
        return {
            "format": "gguf", "status": "INCOMPLETE", "bytes": size,
            "proof": {"kind": "gguf-header", "reason": f"unreadable: {exc}"},
        }

    if len(head) < HEADER or head[:4] != MAGIC:
        return {
            "format": "gguf", "status": "INCOMPLETE", "bytes": size,
            "proof": {"kind": "gguf-header", "reason": "truncated or bad magic"},
        }

    version, tensor_count, metadata_count = struct.unpack("<IQQ", head[4:HEADER])
    if tensor_count == 0:
        status = "NON_MODEL"
        reason = "header declares zero tensors (vocabulary/auxiliary GGUF)"
    else:
        status = "BASELINE"
        reason = None
    return {
        "format": "gguf", "status": status, "bytes": size,
        "proof": {
            "kind": "gguf-header",
            "version": version,
            "tensor_count": tensor_count,
            "metadata_count": metadata_count,
            "reason": reason,
        },
    }


def digest(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    return f"sha256:{hasher.hexdigest()}"
