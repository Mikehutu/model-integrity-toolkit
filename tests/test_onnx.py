"""Task 3: ONNX adapter — external-data presence is the completeness proof.

ONNX models can keep weights in sibling `.onnx_data` files. A graph whose
external data is missing loads as a broken model, so it must never be recorded
as a baseline. This adapter scans the graph bytes for external-data references
and requires each referenced file to exist. It is a heuristic, not a protobuf
parse, and says so in the proof.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from mit.formats import onnx


def _write_onnx(path: str, body: bytes) -> str:
    with open(path, "wb") as handle:
        handle.write(body)
    return path


class OnnxTests(unittest.TestCase):
    def test_no_external_data_is_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_onnx(os.path.join(tmp, "m.onnx"), b"\x08\x08" + b"\0" * 32)
            result = onnx.inspect(path)
            self.assertEqual(result["status"], "BASELINE")
            self.assertEqual(result["proof"]["external_files"], [])

    def test_present_external_data_is_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_onnx(os.path.join(tmp, "weights.onnx_data"), b"\0" * 16)
            path = _write_onnx(
                os.path.join(tmp, "m.onnx"),
                b"\x08\x08" + b"location:weights.onnx_data" + b"\0" * 32,
            )
            result = onnx.inspect(path)
            self.assertEqual(result["status"], "BASELINE")
            self.assertEqual(result["proof"]["external_files"], ["weights.onnx_data"])

    def test_missing_external_data_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_onnx(
                os.path.join(tmp, "m.onnx"),
                b"\x08\x08" + b"location:weights.onnx_data" + b"\0" * 32,
            )
            result = onnx.inspect(path)
            self.assertEqual(result["status"], "INCOMPLETE")
            self.assertEqual(result["proof"]["missing_external"], ["weights.onnx_data"])

    def test_empty_file_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_onnx(os.path.join(tmp, "m.onnx"), b"")
            self.assertEqual(onnx.inspect(path)["status"], "INCOMPLETE")

    def test_digest_is_file_sha256(self) -> None:
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_onnx(os.path.join(tmp, "m.onnx"), b"abc")
            expected = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(onnx.digest(path), f"sha256:{expected}")


if __name__ == "__main__":
    unittest.main()
