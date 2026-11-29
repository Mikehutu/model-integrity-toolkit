"""Task 2: GGUF header parsing must prove completeness without reading payloads.

A GGUF file carries its tensor count and metadata count in the first 24 bytes.
A truncated header is not a model; a header with zero tensors is not a model
either. Neither may be recorded as a baseline.
"""

from __future__ import annotations

import os
import struct
import tempfile
import unittest

from mit.formats import gguf


def _write_gguf(path: str, tensors: int = 7, metadata: int = 5, version: int = 3,
                truncate: int | None = None) -> str:
    header = b"GGUF" + struct.pack("<IQQ", version, tensors, metadata)
    payload = header + b"\0" * 64
    if truncate is not None:
        payload = payload[:truncate]
    with open(path, "wb") as handle:
        handle.write(payload)
    return path


class GgufTests(unittest.TestCase):
    def test_valid_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_gguf(os.path.join(tmp, "m.gguf"))
            result = gguf.inspect(path)
            self.assertEqual(result["status"], "BASELINE")
            self.assertEqual(result["proof"]["tensor_count"], 7)
            self.assertEqual(result["proof"]["metadata_count"], 5)
            self.assertEqual(result["proof"]["version"], 3)

    def test_zero_tensors_is_not_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_gguf(os.path.join(tmp, "m.gguf"), tensors=0)
            self.assertEqual(gguf.inspect(path)["status"], "INCOMPLETE")

    def test_truncated_header_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_gguf(os.path.join(tmp, "m.gguf"), truncate=12)
            self.assertEqual(gguf.inspect(path)["status"], "INCOMPLETE")

    def test_bad_magic_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.gguf")
            with open(path, "wb") as handle:
                handle.write(b"NOPE" + struct.pack("<IQQ", 3, 7, 5))
            self.assertEqual(gguf.inspect(path)["status"], "INCOMPLETE")

    def test_missing_path_is_incomplete_not_a_crash(self) -> None:
        result = gguf.inspect("/nonexistent/dangling.gguf")
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertIn("missing", result["proof"]["reason"])

    def test_digest_is_file_sha256(self) -> None:
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_gguf(os.path.join(tmp, "m.gguf"))
            expected = hashlib.sha256(open(path, "rb").read()).hexdigest()
            self.assertEqual(gguf.digest(path), f"sha256:{expected}")


if __name__ == "__main__":
    unittest.main()
