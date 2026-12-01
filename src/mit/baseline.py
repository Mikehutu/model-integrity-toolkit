"""Baseline store: JSON, keyed by host + path, with repo/sha as secondary keys."""

from __future__ import annotations

import datetime as dt
import json
import os

SCHEMA_VERSION = 3


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _migrate(data: dict) -> dict:
    """Bring older stores forward.

    v1 → v2: add the completeness proof every record should have carried.
    v2 → v3: payload hashes are optional; records written before v3 keep
    ``payload = None`` and ``verify`` falls back to the structural digest only.
    """
    original = int(data.get("version", 1))
    if original >= SCHEMA_VERSION:
        return data
    for entry in data.get("entries", []):
        entry.setdefault("format", "hf")
        if "proof" not in entry:
            entry["proof"] = {
                "kind": "hf-index",
                "weights_present": entry.get("weights_present"),
                "weights_expected": entry.get("weights_expected"),
                "nested": entry.get("nested"),
            }
        entry.setdefault("payload", None)
        if original < 2:
            entry.setdefault("migrated_from_v1", True)
    data["version"] = SCHEMA_VERSION
    return data


def load(store: str) -> dict:
    path = os.path.expanduser(store)
    if not os.path.exists(path):
        return {"version": SCHEMA_VERSION, "created": _now(), "entries": []}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    data.setdefault("entries", [])
    return _migrate(data)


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


def make_entry(host: str, state, digest: str, inventory: dict, payload: dict | None = None) -> dict:
    return record(
        host=host,
        path=state.path,
        fmt="hf",
        status=state.status,
        proof={
            "kind": "hf-index",
            "weights_present": state.weights_present,
            "weights_expected": state.weights_expected,
            "nested": state.nested,
        },
        digest=digest,
        bytes_=state.bytes,
        repo=state.repo,
        sha=state.sha,
        inventory=inventory,
        payload=payload,
    )


def record(host: str, path: str, fmt: str, status: str, proof: dict, digest: str,
           bytes_: int, repo: str | None = None, sha: str | None = None,
           inventory: dict | None = None, payload: dict | None = None) -> dict:
    inventory = inventory or {}
    return {
        "host": host,
        "path": path,
        "format": fmt,
        "repo": repo,
        "sha": sha,
        "digest": digest,
        "status": status,
        "proof": proof,
        "bytes": bytes_,
        "flagged": inventory.get("n_files_flagged"),
        "has_executable": inventory.get("has_executable"),
        "findings": [
            {"path": f.get("relative_path"), "severity": f.get("severity")}
            for f in inventory.get("findings", [])
        ],
        "payload": payload,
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
        "| Host | Repo | SHA | Status | Shards | Digest | Payload | Exec | Recorded |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for e in data["entries"]:
        proof = e.get("proof") or {}
        if proof.get("kind") == "hf-index":
            shards = f"{proof.get('weights_present')}/{proof.get('weights_expected') or '?'}"
        elif proof.get("kind") == "fileset":
            shards = f"{proof.get('file_count', '?')} files"
        elif proof.get("kind") == "gguf-header":
            shards = f"{proof.get('tensor_count', '?')} tensors"
        else:
            shards = proof.get("kind", "?")
        digest = (e.get("digest") or "")[:16]
        payload = e.get("payload") or {}
        payload_digest = (payload.get("digest") or "—")[:12]
        lines.append(
            f"| {e.get('host')} | {e.get('repo') or e.get('path')} | "
            f"{(e.get('sha') or '')[:10]} | {e.get('status')} | {shards} | "
            f"{digest} | {payload_digest} | {e.get('has_executable')} | "
            f"{(e.get('recorded_at') or '')[:10]} |"
        )
    return "\n".join(lines)
