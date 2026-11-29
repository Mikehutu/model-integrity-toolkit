"""Snapshot completeness, derived from the shard index — never from "has weights"."""

from __future__ import annotations

import glob
import json
import os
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


def expected_shards(snapshot: str) -> int | None:
    """Unique shard files declared by model.safetensors.index.json, or None."""
    indexes = glob.glob(os.path.join(snapshot, "*.index.json"))
    if not indexes:
        return None
    try:
        with open(indexes[0], "r", encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
        return len(set(weight_map.values()))
    except Exception:
        return -1


def inspect(snapshot: str) -> SnapshotState:
    """Walk the snapshot and classify it. Never writes to the model store."""
    snapshot = os.path.abspath(os.path.expanduser(snapshot))
    present: list[str] = []
    nbytes = 0
    for root, _, files in os.walk(snapshot):
        for name in files:
            full = os.path.join(root, name)
            if name.endswith(".safetensors"):
                present.append(os.path.relpath(full, snapshot))
            try:
                nbytes += os.path.getsize(full)
            except OSError:
                pass

    expected = expected_shards(snapshot)
    nested = any(os.sep in item for item in present)
    top_level = bool(present) and not nested

    if not present:
        status = NO_WEIGHTS
    elif expected is not None and expected >= 0 and len(present) < expected:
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
