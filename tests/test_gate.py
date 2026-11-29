"""Tests for the completeness classifier, baseline store and verify gate.

The digest engine is stubbed: these tests assert the gate's logic (what counts
as verifiable, what exits 1 vs 2), not weightprobe's hashing.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from mit import baseline, cli, completeness, digest


def _snapshot(root: str, shards: int, *, index: bool = True, nested: bool = False,
              expected: int | None = None) -> str:
    os.makedirs(root, exist_ok=True)
    names = []
    for i in range(1, shards + 1):
        rel = f"part/sub{i}.safetensors" if nested else f"model-{i:05d}-of-{shards:05d}.safetensors"
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(b"\0" * 8)
        names.append(rel)
    if index:
        weight_map = {f"layer{i}.weight": names[i % len(names)] for i in range(len(names) or 1)}
        if expected is not None:
            weight_map = {f"layer{i}.weight": f"model-{i + 1:05d}-of-{expected:05d}.safetensors"
                          for i in range(expected)}
        with open(os.path.join(root, "model.safetensors.index.json"), "w", encoding="utf-8") as handle:
            json.dump({"weight_map": weight_map}, handle)
    return root


class CompletenessTests(unittest.TestCase):
    def test_complete_snapshot_is_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = completeness.inspect(_snapshot(tmp, 3))
            self.assertEqual(state.status, completeness.BASELINE)
            self.assertEqual((state.weights_present, state.weights_expected), (3, 3))
            self.assertTrue(state.verifiable)

    def test_partial_snapshot_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = completeness.inspect(_snapshot(tmp, 2, expected=48))
            self.assertEqual(state.status, completeness.INCOMPLETE)
            self.assertEqual(state.weights_expected, 48)
            self.assertFalse(state.verifiable)

    def test_single_shard_without_index_infers_expected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = completeness.inspect(_snapshot(tmp, 1, index=False))
            self.assertEqual(state.status, completeness.BASELINE)
            self.assertEqual(state.weights_expected, 1)

    def test_single_file_without_shard_naming_stays_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "model.safetensors"), "wb").close()
            state = completeness.inspect(tmp)
            self.assertEqual(state.status, completeness.BASELINE)
            self.assertIsNone(state.weights_expected)

    def test_nested_only_layout_is_not_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = completeness.inspect(_snapshot(tmp, 2, index=False, nested=True))
            self.assertEqual(state.status, completeness.NESTED_LAYOUT)
            self.assertFalse(state.verifiable)

    def test_no_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = completeness.inspect(tmp)
            self.assertEqual(state.status, completeness.NO_WEIGHTS)

    def test_repo_and_sha_derived_from_hub_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = os.path.join(tmp, "models--org--name", "snapshots", "abc123")
            state = completeness.inspect(_snapshot(snap, 1, index=False))
            self.assertEqual(state.repo, "org/name")
            self.assertEqual(state.sha, "abc123")


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.store = os.path.join(self.root, "baseline.json")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _patches(self, live: str, empty: str = "EMPTY"):
        return (
            mock.patch.object(digest, "hash_dir", return_value=live),
            mock.patch.object(digest, "empty_digest", return_value=empty),
            mock.patch.object(digest, "inventory", return_value={"n_files_flagged": 0, "has_executable": False, "findings": []}),
        )

    def test_verify_match_against_store(self) -> None:
        snap = _snapshot(os.path.join(self.root, "a"), 2)
        p1, p2, p3 = self._patches("DIGEST_A")
        with p1, p2, p3:
            self.assertEqual(cli.main(["baseline", snap, "--store", self.store, "--host", "h1"]), 0)
            self.assertEqual(cli.main(["verify", snap, "--store", self.store, "--host", "h1"]), 0)

    def test_verify_mismatch_exits_1(self) -> None:
        snap = _snapshot(os.path.join(self.root, "a"), 2)
        p1, p2, p3 = self._patches("DIGEST_A")
        with p1, p2, p3:
            cli.main(["baseline", snap, "--store", self.store, "--host", "h1"])
        p1, p2, p3 = self._patches("DIGEST_B")
        with p1, p2, p3:
            self.assertEqual(cli.main(["verify", snap, "--store", self.store, "--host", "h1"]), 1)

    def test_incomplete_exits_2_and_is_not_recorded(self) -> None:
        snap = _snapshot(os.path.join(self.root, "partial"), 2, expected=48)
        p1, p2, p3 = self._patches("DIGEST_P")
        with p1, p2, p3:
            self.assertEqual(cli.main(["baseline", snap, "--store", self.store, "--host", "h1"]), 2)
            self.assertEqual(cli.main(["verify", snap, "--store", self.store, "--host", "h1"]), 2)
        data = json.load(open(self.store))
        self.assertEqual(data["entries"], [])

    def test_empty_digest_collision_exits_2(self) -> None:
        snap = _snapshot(os.path.join(self.root, "emptyish"), 1, index=False)
        p1, p2, p3 = self._patches("EMPTY", empty="EMPTY")
        with p1, p2, p3:
            self.assertEqual(cli.main(["scan", snap, "--json"]), 2)
            self.assertEqual(cli.main(["verify", snap, "--store", self.store, "--host", "h1"]), 2)

    def test_verify_against_directory(self) -> None:
        cache = _snapshot(os.path.join(self.root, "cache", "models--o--n", "snapshots", "abc"), 2)
        served = _snapshot(os.path.join(self.root, "served", "kit", "abc", "model"), 2)
        with mock.patch.object(digest, "hash_dir", side_effect=lambda p, *a, **k: "DIGEST_S"), \
             mock.patch.object(digest, "empty_digest", return_value="EMPTY"), \
             mock.patch.object(digest, "inventory", return_value={}):
            self.assertEqual(cli.main(["verify", served, "--against", cache]), 0)
        with mock.patch.object(
            digest, "hash_dir",
            side_effect=lambda p, *a, **k: "DIGEST_S" if "served" in p else "DIGEST_T",
        ), mock.patch.object(digest, "empty_digest", return_value="EMPTY"), \
           mock.patch.object(digest, "inventory", return_value={}):
            self.assertEqual(cli.main(["verify", served, "--against", cache]), 1)

    def test_report_renders_recorded_rows(self) -> None:
        snap = _snapshot(os.path.join(self.root, "a"), 2)
        p1, p2, p3 = self._patches("DIGEST_A")
        with p1, p2, p3:
            cli.main(["baseline", snap, "--store", self.store, "--host", "h1"])
        table = baseline.to_markdown(baseline.load(self.store))
        self.assertIn("| h1 |", table)
        self.assertIn("BASELINE", table)
        self.assertIn("2/2", table)

    def test_baseline_upsert_is_idempotent(self) -> None:
        snap = _snapshot(os.path.join(self.root, "a"), 2)
        p1, p2, p3 = self._patches("DIGEST_A")
        with p1, p2, p3:
            cli.main(["baseline", snap, "--store", self.store, "--host", "h1"])
            cli.main(["baseline", snap, "--store", self.store, "--host", "h1"])
        self.assertEqual(len(baseline.load(self.store)["entries"]), 1)


if __name__ == "__main__":
    unittest.main()
