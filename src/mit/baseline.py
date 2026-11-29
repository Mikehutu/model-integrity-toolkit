"""Baseline store: JSON, keyed by host + path, with repo/sha as secondary keys."""

from __future__ import annotations

import datetime as dt
import json
import os

SCHEMA_VERSION = 1


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def load(store: str) -> dict:
    path = os.path.expanduser(store)
    if not os.path.exists(path):
        return {"version": SCHEMA_VERSION, "created": _now(), "entries": []}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("entries", [])
    data.setdefault("version", SCHEMA_VERSION)
    return data


def save(store: str, data: dict) -> str:
    path = os.path.expanduser(store)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)
        handle.write("\n")
    os.replace(tmp, path)
    return path


def make_entry(host: str, state, digest: str, inventory: dict) -> dict:
    return {
        "host": host,
        "path": state.path,
        "repo": state.repo,
        "sha": state.sha,
        "digest": digest,
        "status": state.status,
        "weights_present": state.weights_present,
        "weights_expected": state.weights_expected,
        "bytes": state.bytes,
        "nested": state.nested,
        "flagged": inventory.get("n_files_flagged"),
        "has_executable": inventory.get("has_executable"),
        "findings": [
            {"path": f.get("relative_path"), "severity": f.get("severity")}
            for f in inventory.get("findings", [])
        ],
        "recorded_at": _now(),
    }


def upsert(data: dict, entry: dict) -> str:
    """Replace the entry with the same host+path (or append). Returns 'updated'/'added'."""
    for i, existing in enumerate(data["entries"]):
        if existing.get("host") == entry["host"] and existing.get("path") == entry["path"]:
            data["entries"][i] = entry
            return "updated"
    data["entries"].append(entry)
    return "added"


def find(data: dict, host: str, path: str, repo: str | None, sha: str | None) -> dict | None:
    """Exact path first; then repo+sha on the same host (covers materialised copies)."""
    path = os.path.abspath(os.path.expanduser(path))
    for entry in data["entries"]:
        if entry.get("host") == host and entry.get("path") == path:
            return entry
    if repo and sha:
        for entry in data["entries"]:
            if (
                entry.get("host") == host
                and entry.get("repo") == repo
                and entry.get("sha") == sha
                and entry.get("status") == "BASELINE"
            ):
                return entry
    return None


def to_markdown(data: dict) -> str:
    lines = [
        "| Host | Repo | SHA | Status | Shards | Digest | Exec | Recorded |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in data["entries"]:
        shards = f"{e.get('weights_present')}/{e.get('weights_expected') or '?'}"
        digest = (e.get("digest") or "")[:16]
        lines.append(
            f"| {e.get('host')} | {e.get('repo') or e.get('path')} | "
            f"{(e.get('sha') or '')[:10]} | {e.get('status')} | {shards} | "
            f"{digest} | {e.get('has_executable')} | {(e.get('recorded_at') or '')[:10]} |"
        )
    return "\n".join(lines)
