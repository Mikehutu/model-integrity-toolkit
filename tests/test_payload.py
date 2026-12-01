"""Payload-layer tests.

`weightprobe hash` fingerprints layout, not bytes: flipping a tensor byte leaves
its digest unchanged. These tests cover the SHA-256 layer that closes that gap.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mit import baseline, cli, completeness, digest, payload


def _write(path: str, data: bytes = b"\0" * 8) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)


class PayloadHashTests(unittest.TestCase):
    def test_hashes_every_weight_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, "model-00001-of-00002.safetensors"))
            _write(os.path.join(tmp, "sub", "model-00002-of-00002.safetensors"))
            files = payload.hash_files(tmp)
            self.assertEqual(
                sorted(files),
                ["model-00001-of-00002.safetensors", "sub/model-00002-of-00002.safetensors"],
            )

    def test_flipped_byte_changes_file_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.safetensors")
            _write(path)
            before = payload.hash_files(tmp)
            with open(path, "r+b") as handle:
                handle.seek(0)
                handle.write(b"\xff")
            after = payload.hash_files(tmp)
            self.assertNotEqual(before["model.safetensors"], after["model.safetensors"])

    def test_compare_detects_modified_file(self) -> None:
        recorded = {"a.safetensors": "1" * 64}
        live = {"a.safetensors": "2" * 64}
        ok, changes = payload.compare(recorded, live)
        self.assertFalse(ok)
        self.assertEqual(changes["modified"], ["a.safetensors"])

    def test_compare_detects_added_and_removed(self) -> None:
        ok, changes = payload.compare({"a.safetensors": "1"}, {"b.safetensors": "1"})
        self.assertFalse(ok)
        self.assertEqual(changes["added"], ["b.safetensors"])
        self.assertEqual(changes["removed"], ["a.safetensors"])

    def test_compare_accepts_identical(self) -> None:
        ok, changes = payload.compare({"a": "1"}, {"a": "1"})
        self.assertTrue(ok)
        self.assertEqual(changes, {"added": [], "removed": [], "modified": []})

    def test_digest_is_order_independent(self) -> None:
        first = {"b.safetensors": "2", "a.safetensors": "1"}
        second = {"a.safetensors": "1", "b.safetensors": "2"}
        self.assertEqual(payload.digest(first), payload.digest(second))

    def test_digest_changes_with_content(self) -> None:
        self.assertNotEqual(
            payload.digest({"a": "1"}),
            payload.digest({"a": "2"}),
        )

    def test_non_weight_files_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, "model.safetensors"))
            _write(os.path.join(tmp, "config.json"), b"{}")
            _write(os.path.join(tmp, "README.md"), b"# hi")
            self.assertEqual(list(payload.hash_files(tmp)), ["model.safetensors"])

    def test_symlinks_are_followed(self) -> None:
        """HuggingFace snapshots are symlinks into ../../blobs; they must hash."""
        with tempfile.TemporaryDirectory() as tmp:
            blobs = os.path.join(tmp, "blobs")
            os.makedirs(blobs)
            blob = os.path.join(blobs, "abc123")
            _write(blob)
            snap = os.path.join(tmp, "snapshot")
            os.makedirs(snap)
            os.symlink(os.path.join("..", "blobs", "abc123"),
                       os.path.join(snap, "model.safetensors"))
            files = payload.hash_files(snap)
            self.assertEqual(list(files), ["model.safetensors"])
            self.assertEqual(files["model.safetensors"], payload.hash_file(Path(blob)))

    def test_broken_symlink_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink(os.path.join(tmp, "missing"), os.path.join(tmp, "gone.safetensors"))
            self.assertEqual(payload.hash_files(tmp), {})


class TamperGateTests(unittest.TestCase):
    """A baseline must fail closed when the payload changes, even if the
    structural digest is identical (which is exactly what weightprobe does)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.store = os.path.join(self.root, "baseline.json")
        self.snap = os.path.join(self.root, "m")
        os.makedirs(self.snap)
        self.shard = os.path.join(self.snap, "model.safetensors")
        _write(self.shard)
        with open(os.path.join(self.snap, "model.safetensors.index.json"), "w", encoding="utf-8") as handle:
            json.dump({"weight_map": {"w": "model.safetensors"}}, handle)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _patched(self):
        return (
            mock.patch.object(digest, "hash_dir", return_value="STRUCTURAL_SAME"),
            mock.patch.object(digest, "empty_digest", return_value="EMPTY"),
            mock.patch.object(digest, "inventory", return_value={}),
        )

    def test_flipped_byte_fails_verify(self) -> None:
        p1, p2, p3 = self._patched()
        with p1, p2, p3:
            self.assertEqual(
                cli.main(["baseline", self.snap, "--store", self.store, "--host", "h1"]), 0
            )
        with open(self.shard, "r+b") as handle:
            handle.seek(0)
            handle.write(b"\xff")
        p1, p2, p3 = self._patched()
        with p1, p2, p3:
            self.assertEqual(
                cli.main(["verify", self.snap, "--store", self.store, "--host", "h1"]), 1
            )

    def test_untouched_payload_still_verifies(self) -> None:
        p1, p2, p3 = self._patched()
        with p1, p2, p3:
            cli.main(["baseline", self.snap, "--store", self.store, "--host", "h1"])
            self.assertEqual(
                cli.main(["verify", self.snap, "--store", self.store, "--host", "h1"]), 0
            )

    def test_structural_only_baseline_is_labelled(self) -> None:
        data = {
            "version": 2,
            "created": "2026-01-01T00:00:00Z",
            "entries": [{
                "host": "h1",
                "path": os.path.abspath(self.snap),
                "format": "hf",
                "repo": None,
                "sha": None,
                "digest": "STRUCTURAL_SAME",
                "status": "BASELINE",
                "proof": {"kind": "hf-index", "weights_present": 1, "weights_expected": 1, "nested": False},
                "bytes": 8,
                "flagged": 0,
                "has_executable": False,
                "findings": [],
                "recorded_at": "2026-01-01T00:00:00Z",
            }],
        }
        baseline.save(self.store, data)
        p1, p2, p3 = self._patched()
        with p1, p2, p3:
            self.assertEqual(
                cli.main(["verify", self.snap, "--store", self.store, "--host", "h1"]), 0
            )
        migrated = baseline.load(self.store)
        self.assertIsNone(migrated["entries"][0]["payload"])


if __name__ == "__main__":
    unittest.main()
