"""Audit sweep: discover model artifacts under declared roots and classify them."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

from . import completeness, digest
from .formats import gguf, onnx, fileset

MODEL_FILE_EXT = {".gguf": "gguf", ".onnx": "onnx"}
WEIGHT_EXT = {".safetensors", ".ckpt", ".bin", ".pth", ".pt"}


HF_BOOKKEEPING = {".no_exist"}


def _excluded(path: str, patterns: tuple[str, ...]) -> bool:
    if Path(path).name in HF_BOOKKEEPING:
        return True
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def _is_hf_snapshot(path: str) -> bool:
    parts = Path(path).parts
    if "snapshots" not in parts:
        return False
    index = parts.index("snapshots")
    # The snapshot is the directory *below* `snapshots/`, not `snapshots/` itself.
    if index + 1 >= len(parts):
        return False
    return parts[index - 1].startswith("models--")


def _is_hf_dir(path: str, filenames) -> bool:
    names = [name.lower() for name in filenames]
    if "model.safetensors.index.json" in names:
        return True
    return any(re.match(r"model-\d+-of-\d+\.safetensors$", name) for name in names)


def discover(roots, include_onnx: bool = False, exclude: tuple[str, ...] = ()):
    """Yield (path, format) for every model artifact under the roots.

    Rules, in order: HF snapshot dir -> one artifact, do not descend; a dir with
    an HF index or shard filenames -> one HF artifact (materialised copies);
    model files (.gguf/.onnx) -> one artifact each; a dir holding weight files
    -> one fileset artifact, do not descend; anything else -> keep walking.
    """
    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        seen: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            real = os.path.realpath(dirpath)
            if real in seen:
                dirnames[:] = []
                continue
            seen.add(real)
            if _excluded(dirpath, exclude):
                dirnames[:] = []
                continue
            if _is_hf_snapshot(dirpath) or _is_hf_dir(dirpath, filenames):
                yield dirpath, "hf"
                dirnames[:] = []
                continue

            file_hits = []
            for name in filenames:
                ext = os.path.splitext(name)[1].lower()
                if ext in MODEL_FILE_EXT:
                    if ext == ".onnx" and not include_onnx:
                        continue
                    file_hits.append((os.path.join(dirpath, name), MODEL_FILE_EXT[ext]))
            if file_hits:
                for item in sorted(file_hits):
                    yield item
                continue

            if any(os.path.splitext(name)[1].lower() in WEIGHT_EXT for name in filenames):
                yield dirpath, "fileset"
                dirnames[:] = []


def inspect_artifact(path: str, fmt: str, weightprobe: str | None = None) -> dict:
    """Return {format, status, proof, digest, bytes, digest_valid}."""
    if fmt == "hf":
        state = completeness.inspect(path)
        if state.status == "NESTED_LAYOUT":
            # Diffusers-style repos keep weights in transformer/ and vae/, which
            # weightprobe's top-level hash cannot see. A file manifest can prove
            # them, so fall back to the fileset adapter instead of reporting them
            # as unverifiable.
            result = fileset.inspect(path)
            value = fileset.digest(path) if result["status"] == "BASELINE" else None
            return {**result, "digest": value, "digest_valid": value is not None,
                    "repo": state.repo, "sha": state.sha, "inventory": {}}
        value = digest.hash_dir(state.path, weightprobe)
        empty = digest.empty_digest(weightprobe)
        valid = state.verifiable and bool(value) and value != empty
        return {
            "format": "hf",
            "status": state.status,
            "proof": {
                "kind": "hf-index",
                "weights_present": state.weights_present,
                "weights_expected": state.weights_expected,
                "nested": state.nested,
            },
            "digest": value,
            "bytes": state.bytes,
            "digest_valid": valid,
            "repo": state.repo,
            "sha": state.sha,
            "inventory": digest.inventory(state.path, weightprobe) if valid else {},
        }

    if fmt == "gguf":
        result = gguf.inspect(path)
        value = gguf.digest(path) if result["status"] == "BASELINE" else None
        return {**result, "digest": value, "digest_valid": value is not None,
                "repo": None, "sha": None, "inventory": {}}

    if fmt == "onnx":
        result = onnx.inspect(path)
        value = onnx.digest(path) if result["status"] == "BASELINE" else None
        return {**result, "digest": value, "digest_valid": value is not None,
                "repo": None, "sha": None, "inventory": {}}

    result = fileset.inspect(path)
    value = fileset.digest(path) if result["status"] == "BASELINE" else None
    return {**result, "digest": value, "digest_valid": value is not None,
            "repo": None, "sha": None, "inventory": {}}


def to_markdown(host: str, rows: list[dict], recorded: int) -> str:
    by_format: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_format.setdefault(
            row["format"], {"count": 0, "baseline": 0, "unverifiable": 0, "non_model": 0}
        )
        bucket["count"] += 1
        if row["status"] == "NON_MODEL":
            bucket["non_model"] += 1
        elif row["digest_valid"]:
            bucket["baseline"] += 1
        else:
            bucket["unverifiable"] += 1

    total_bytes = sum(row["bytes"] for row in rows)
    unverifiable = [
        row for row in rows if not row["digest_valid"] and row["status"] != "NON_MODEL"
    ]
    non_models = [row for row in rows if row["status"] == "NON_MODEL"]
    execs = [row for row in rows if (row.get("inventory") or {}).get("has_executable")]

    lines = [
        f"# Model integrity audit — {host}",
        "",
        f"Artifacts: **{len(rows)}** · recorded: **{recorded}** · "
        f"unverifiable: **{len(unverifiable)}** · not models: **{len(non_models)}** · "
        f"bytes: **{total_bytes / 1e9:.1f} GB**",
        "",
        "## By format",
        "",
        "| Format | Count | Baseline | Unverifiable | Not models |",
        "|---|---|---|---|---|",
    ]
    for fmt, bucket in sorted(by_format.items()):
        lines.append(
            f"| {fmt} | {bucket['count']} | {bucket['baseline']} | "
            f"{bucket['unverifiable']} | {bucket['non_model']} |"
        )

    lines += ["", "## Unverifiable", ""]
    if unverifiable:
        for row in unverifiable:
            lines.append(f"- `{row['path']}` — {row['status']}")
    else:
        lines.append("- none")

    lines += ["", "## Not models (skipped)", ""]
    lines.append(f"- {len(non_models)} artifact(s) with no tensors (vocabulary/auxiliary GGUF)")

    lines += ["", "## Executables flagged", ""]
    if execs:
        for row in execs:
            names = [f.get("path") for f in (row.get("inventory") or {}).get("findings", [])]
            lines.append(f"- `{row['path']}` — {', '.join(n for n in names if n) or 'see inventory'}")
    else:
        lines.append("- none")

    return "\n".join(lines) + "\n"
