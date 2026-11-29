"""Format adapters: route an artifact to the adapter that can prove completeness.

Detection is by artifact shape. A served copy of a sharded model has no
`snapshots/` segment in its path but is still HF-layout, so shard filenames and
the index file select the HF adapter too.
"""

from __future__ import annotations

import os
from pathlib import Path

HF = "hf"
GGUF = "gguf"
ONNX = "onnx"
FILESET = "fileset"

__all__ = ["HF", "GGUF", "ONNX", "FILESET", "detect", "ADAPTERS"]


def _is_hf_layout(path: Path) -> bool:
    if "snapshots" in path.parts:
        return True
    try:
        names = [entry.name.lower() for entry in path.iterdir()]
    except OSError:
        return False
    if "model.safetensors.index.json" in names or "model.safetensors" in names:
        return True
    return any(
        name.startswith("model-") and name.endswith(".safetensors") and "-of-" in name
        for name in names
    )


def detect(path: str) -> str:
    """Return the adapter name for a file or directory."""
    p = Path(os.path.expanduser(path))
    name = p.name.lower()
    if name.endswith(".gguf"):
        return GGUF
    if name.endswith(".onnx"):
        return ONNX
    # A hub snapshot path is HF by construction, even before the dir is read.
    if "snapshots" in p.parts:
        return HF
    if p.is_dir() and _is_hf_layout(p):
        return HF
    return FILESET


# Adapter callables are registered lazily to keep this module import-cheap and
# avoid a cycle: each adapter module exposes `inspect(path)`.
ADAPTERS: dict[str, object] = {}
