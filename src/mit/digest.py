"""Digest engine: thin wrapper over weightprobe's structural hash, plus the
empty-directory collision check that makes an unpopulated snapshot obvious."""

from __future__ import annotations

import os
import subprocess
import tempfile

DEFAULT_BIN = os.path.expanduser("~/.venvs/wp-0.4.0/bin/weightprobe")


def weightprobe_bin(explicit: str | None = None) -> str:
    return explicit or os.environ.get("WEIGHTPROBE") or DEFAULT_BIN


def hash_dir(path: str, bin_path: str | None = None, timeout: int = 900) -> str | None:
    """Return the weightprobe structural digest, or None when it cannot be read."""
    try:
        res = subprocess.run(
            [weightprobe_bin(bin_path), "hash", path],
            capture_output=True, text=True, timeout=timeout,
        )
    except Exception:
        return None
    parts = (res.stdout or "").split()
    if len(parts) >= 2 and parts[0].startswith("weightprobe-hash"):
        return parts[1]
    return None


def inventory(path: str, bin_path: str | None = None, timeout: int = 900) -> dict:
    """weightprobe inventory --json, or {} when unavailable."""
    try:
        res = subprocess.run(
            [weightprobe_bin(bin_path), "inventory", path, "--json"],
            capture_output=True, text=True, timeout=timeout,
        )
    except Exception:
        return {}
    if (res.stdout or "").strip().startswith("{"):
        try:
            return __import__("json").loads(res.stdout)
        except Exception:
            return {}
    return {}


_empty_cache: str | None = None


def empty_digest(bin_path: str | None = None) -> str | None:
    """The digest weightprobe returns for a directory with no top-level weights.

    Every NO_WEIGHTS snapshot and every nested-only layout collides on this
    value. A baseline must never record it, and verify must treat it as
    unverifiable rather than as a match.
    """
    global _empty_cache
    if _empty_cache is not None:
        return _empty_cache
    with tempfile.TemporaryDirectory() as tmp:
        _empty_cache = hash_dir(tmp, bin_path)
    return _empty_cache


def verify_against_dir(path: str, baseline: str, bin_path: str | None = None) -> tuple[bool, str]:
    """weightprobe's structured diff (`verify --baseline <dir>`), which catches
    adapter presence and tensor-count changes a bare digest compare cannot name."""
    try:
        res = subprocess.run(
            [weightprobe_bin(bin_path), "verify", path, "--baseline", baseline, "--json"],
            capture_output=True, text=True, timeout=900,
        )
    except Exception as exc:
        return False, f"verify failed to run: {exc}"
    if res.returncode == 0:
        return True, "match"
    return False, (res.stdout or res.stderr or "mismatch").strip()[:400]
