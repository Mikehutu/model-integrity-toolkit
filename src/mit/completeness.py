"""Snapshot completeness, derived from the shard index — never from "has weights"."""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, asdict

BASELINE = "BASELINE"
INCOMPLETE = "INCOMPLETE"
NO_WEIGHTS = "NO_WEIGHTS"
NESTED_LAYOUT = "NESTED_LAYOUT"


@dataclass
class SnapshotState:
    path: str
    repo: str | None
    sha: str | None
    weights_present: int
    weights_expected: int | None
    status: str
    bytes: int
    nested: bool

    @property
    def verifiable(self) -> bool:
        return self.status == BASELINE

    def as_dict(self) -> dict:
        return asdict(self)


def _repo_and_sha(path: str) -> tuple[str | None, str | None]:
    parts = path.rstrip("/").split(os.sep)
    if "snapshots" in parts:
        i = parts.index("snapshots")
        if i >= 2 and i + 1 < len(parts):
            repo = parts[i - 1]
            if repo.startswith("models--"):
                repo = repo[len("models--"):].replace("--", "/")
            return repo, parts[i + 1]
    return None, None


def _declared_index_shards(snapshot: str) -> tuple[int | None, set[str] | None]:
    """Return ``(expected_count, declared_filenames)`` from ``*.index.json`` if present.

    Returns ``(-1, None)`` when an index file exists but is unreadable, corrupt,
    or declares an empty/malformed ``weight_map`` (fail-closed).
    """
    try:
        entries = sorted(os.listdir(snapshot))
    except OSError:
        return -1, None
    indexes = [os.path.join(snapshot, name) for name in entries if name.endswith(".index.json")]
    if not indexes:
        return None, None
    try:
        with open(indexes[0], "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            return -1, None
        weight_map = raw.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return -1, None
        values = {v for v in weight_map.values() if isinstance(v, str) and v.strip()}
        if len(values) == 0 or len(values) != len(set(weight_map.values())):
            return -1, None
        return len(values), values
    except Exception:
        return -1, None


def expected_shards(snapshot: str) -> int | None:
    """Shard count declared by the index, else inferred from shard filenames.

    A materialised serving copy often has no index file; its shard names still
    declare the total (`model-00001-of-00039.safetensors`), so completeness can
    be proven without trusting "the folder has weights".
    """
    index_count, _ = _declared_index_shards(snapshot)
    if index_count is not None:
        return index_count
    try:
        entries = os.listdir(snapshot)
    except OSError:
        return -1
    totals = set()
    for name in entries:
        if name.startswith("model-") and name.endswith(".safetensors"):
            match = re.search(r"-of-(\d+)\.safetensors$", name)
            if match:
                totals.add(int(match.group(1)))
    return max(totals) if totals else None


def inspect(snapshot: str) -> SnapshotState:
    """Walk the snapshot and classify it. Never writes to the model store."""
    snapshot = os.path.abspath(os.path.expanduser(snapshot))
    present: list[str] = []
    nbytes = 0
    for root, _, files in os.walk(snapshot):
        for name in files:
            full = os.path.join(root, name)
            if not os.path.isfile(full):
                continue
            if name.endswith(".safetensors"):
                present.append(os.path.relpath(full, snapshot))
            try:
                nbytes += os.path.getsize(full)
            except OSError:
                pass

    index_count, declared_names = _declared_index_shards(snapshot)
    expected = index_count if index_count is not None else expected_shards(snapshot)
    nested = any(os.sep in item for item in present)
    present_set = set(present)
    missing_declared = bool(
        declared_names is not None and not declared_names.issubset(present_set)
    )

    if not present:
        status = NO_WEIGHTS
    elif expected is not None and expected <= 0:
        status = INCOMPLETE
    elif missing_declared:
        status = INCOMPLETE
    elif expected is not None and len(present) < expected:
        status = INCOMPLETE
    elif expected is None and len(present) > 1:
        status = NESTED_LAYOUT
    elif nested:
        status = NESTED_LAYOUT
    else:
        status = BASELINE

    repo, sha = _repo_and_sha(snapshot)
    return SnapshotState(
        path=snapshot,
        repo=repo,
        sha=sha,
        weights_present=len(present),
        weights_expected=expected,
        status=status,
        bytes=nbytes,
        nested=nested,
    )
