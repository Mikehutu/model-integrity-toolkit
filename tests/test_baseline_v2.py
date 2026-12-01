"""Task 5: baseline store v2 — a record carries the completeness PROOF, not just
a digest. v1 stores (HF-only, no proof) must migrate without losing entries."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from mit import baseline


V1 = {
    "version": 1,
    "created": "2026-11-29T00:00:00Z",
    "entries": [
        {
            "host": "gx10-a",
            "path": "/cache/models--o--n/snapshots/abc",
            "repo": "o/n",
            "sha": "abc",
            "digest": "D1",
            "status": "BASELINE",
            "weights_present": 39,
            "weights_expected": 39,
            "bytes": 100,
            "nested": False,
            "flagged": 0,
            "has_executable": False,
            "findings": [],
            "recorded_at": "2026-11-29T00:00:00Z",
        }
    ],
}


class BaselineV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = os.path.join(self.tmp.name, "baseline.json")
        with open(self.store, "w", encoding="utf-8") as handle:
            json.dump(V1, handle)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_v1_migrates_with_proof(self) -> None:
        data = baseline.load(self.store)
        self.assertEqual(data["version"], baseline.SCHEMA_VERSION)
        entry = data["entries"][0]
        self.assertEqual(entry["format"], "hf")
        self.assertEqual(entry["proof"]["kind"], "hf-index")
        self.assertEqual(entry["proof"]["weights_present"], 39)
        self.assertTrue(entry["migrated_from_v1"])
        self.assertIsNone(entry["payload"])

    def test_migration_is_idempotent(self) -> None:
        baseline.save(self.store, baseline.load(self.store))
        baseline.save(self.store, baseline.load(self.store))
        data = baseline.load(self.store)
        self.assertEqual(len(data["entries"]), 1)
        self.assertEqual(data["version"], baseline.SCHEMA_VERSION)

    def test_v2_round_trip_preserves_proof(self) -> None:
        data = baseline.load(self.store)
        data["entries"][0]["proof"] = {"kind": "fileset", "files": [{"path": "a", "size": 1, "sha256": "x"}]}
        data["entries"][0]["format"] = "fileset"
        baseline.save(self.store, data)
        again = baseline.load(self.store)
        self.assertEqual(again["entries"][0]["proof"]["kind"], "fileset")
        self.assertEqual(again["entries"][0]["format"], "fileset")

    def test_upsert_replaces_same_host_and_path(self) -> None:
        data = baseline.load(self.store)
        replacement = dict(data["entries"][0], digest="D2")
        action = baseline.upsert(data, replacement)
        self.assertEqual(action, "updated")
        self.assertEqual(len(data["entries"]), 1)
        self.assertEqual(data["entries"][0]["digest"], "D2")

    def test_find_falls_back_to_repo_and_sha(self) -> None:
        data = baseline.load(self.store)
        found = baseline.find(data, "gx10-a", "/elsewhere/model", "o/n", "abc")
        self.assertIsNotNone(found)
        self.assertEqual(found["digest"], "D1")


if __name__ == "__main__":
    unittest.main()
