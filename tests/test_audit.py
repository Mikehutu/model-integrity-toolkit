"""Task 6: `audit` walks declared roots, dispatches format adapters, records
provable artifacts and writes one report. ONNX is opt-in until triaged."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from unittest import mock

from mit import audit, cli, digest


def _hf_snapshot(root: str, shards: int, expected: int | None = None) -> str:
    snap = os.path.join(root, "models--org--name", "snapshots", "abc123")
    os.makedirs(snap, exist_ok=True)
    names = []
    for i in range(1, shards + 1):
        rel = f"model-{i:05d}-of-{shards:05d}.safetensors"
        with open(os.path.join(snap, rel), "wb") as handle:
            handle.write(b"\0" * 8)
        names.append(rel)
    total = expected or shards
    weight_map = {f"layer{i}.weight": f"model-{i + 1:05d}-of-{total:05d}.safetensors" for i in range(total)}
    with open(os.path.join(snap, "model.safetensors.index.json"), "w", encoding="utf-8") as handle:
        json.dump({"weight_map": weight_map}, handle)
    return snap


def _gguf(path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"GGUF" + struct.pack("<IQQ", 3, 4, 2) + b"\0" * 32)
    return path


class AuditTests(unittest.TestCase):
    def test_discovery_finds_hf_gguf_and_fileset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap = _hf_snapshot(tmp, 2)
            gguf_path = _gguf(os.path.join(tmp, "models", "a.gguf"))
            fileset_dir = os.path.join(tmp, "comfy", "checkpoints")
            os.makedirs(fileset_dir)
            open(os.path.join(fileset_dir, "x.safetensors"), "wb").close()
            found = {(p, f) for p, f in audit.discover([tmp])}
            self.assertIn((snap, "hf"), found)
            self.assertIn((gguf_path, "gguf"), found)
            self.assertIn((fileset_dir, "fileset"), found)
            self.assertEqual(len(found), 3)

    def test_onnx_is_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "m.onnx"), "wb").write(b"\x08\x08" + b"\0" * 16)
            self.assertEqual(list(audit.discover([tmp])), [])
            self.assertEqual(len(list(audit.discover([tmp], include_onnx=True))), 1)

    def test_served_sharded_copy_is_hf(self) -> None:
        from mit import completeness
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "kit", "abc", "model")
            os.makedirs(d)
            open(os.path.join(d, "model-00001-of-00002.safetensors"), "wb").close()
            open(os.path.join(d, "model-00002-of-00002.safetensors"), "wb").close()
            found = list(audit.discover([tmp]))
            self.assertEqual(found, [(d, "hf")])
            self.assertEqual(completeness.inspect(d).status, "BASELINE")

    def test_symlinked_model_repo_is_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real = os.path.join(tmp, "storage", "models--o--n", "snapshots", "abc")
            os.makedirs(real)
            open(os.path.join(real, "model-00001-of-00001.safetensors"), "wb").close()
            hub = os.path.join(tmp, "hub")
            os.makedirs(hub)
            os.symlink(os.path.join(tmp, "storage", "models--o--n"),
                       os.path.join(hub, "models--o--n"))
            found = list(audit.discover([hub]))
            self.assertEqual(found, [(os.path.join(hub, "models--o--n", "snapshots", "abc"), "hf")])

    def test_no_exist_bookkeeping_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "models--o--n", ".no_exist", "abc")
            os.makedirs(d)
            open(os.path.join(d, "config.json"), "w").close()
            self.assertEqual(list(audit.discover([tmp])), [])

    def test_nested_hf_layout_falls_back_to_fileset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "models--o--n", "snapshots", "abc")
            os.makedirs(os.path.join(d, "transformer"))
            os.makedirs(os.path.join(d, "vae"))
            open(os.path.join(d, "transformer", "m.safetensors"), "wb").close()
            open(os.path.join(d, "vae", "m.safetensors"), "wb").close()
            result = audit.inspect_artifact(d, "hf")
            self.assertEqual(result["status"], "BASELINE")
            self.assertTrue(result["digest_valid"])
            self.assertEqual(result["proof"]["kind"], "fileset")

    def test_audit_records_only_provable_and_reports_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _hf_snapshot(tmp, 2)
            _hf_snapshot(os.path.join(tmp, "partial"), 2, expected=48)
            _gguf(os.path.join(tmp, "models", "a.gguf"))
            store = os.path.join(tmp, "baseline.json")
            report = os.path.join(tmp, "report.md")
            with mock.patch.object(digest, "hash_dir", return_value="DIGEST_HF"), \
                 mock.patch.object(digest, "empty_digest", return_value="EMPTY"), \
                 mock.patch.object(digest, "inventory", return_value={}):
                code = cli.main(["audit", "--roots", tmp, "--store", store, "--report", report])
            self.assertEqual(code, 0)
            data = json.load(open(store))
            self.assertEqual(len(data["entries"]), 2)  # HF complete + GGUF
            text = open(report).read()
            self.assertIn("3", text)          # 3 artifacts seen
            self.assertIn("INCOMPLETE", text)  # the partial one is reported
            self.assertIn("gguf", text)

    def test_audit_strict_fails_on_unverifiable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _hf_snapshot(tmp, 2, expected=48)
            store = os.path.join(tmp, "baseline.json")
            report = os.path.join(tmp, "report.md")
            with mock.patch.object(digest, "hash_dir", return_value="D"), \
                 mock.patch.object(digest, "empty_digest", return_value="EMPTY"), \
                 mock.patch.object(digest, "inventory", return_value={}):
                code = cli.main(["audit", "--roots", tmp, "--store", store,
                                 "--report", report, "--strict"])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
