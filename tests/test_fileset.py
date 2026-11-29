"""Task 4: generic fileset adapter — the fallback for anything without a
structural format (ComfyUI trees, ONNX bundles, materialised copies).

Identity is a manifest of (relpath, size, sha256) over the artifact's files;
the digest is sha256 over the canonical JSON of that manifest, so a re-run is
stable and a one-byte change is visible.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest

from mit.formats import fileset


def _write(root: str, name: str, data: bytes) -> str:
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return path


class FilesetTests(unittest.TestCase):
    def test_manifest_is_sorted_and_hashed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write(tmp, "b.bin", b"bb")
            _write(tmp, "sub/a.bin", b"aa")
            result = fileset.inspect(tmp)
            self.assertEqual(result["status"], "BASELINE")
            paths = [f["path"] for f in result["proof"]["files"]]
            self.assertEqual(paths, ["b.bin", "sub/a.bin"])
            self.assertEqual(result["proof"]["files"][0]["size"], 2)
            self.assertEqual(len(result["proof"]["files"][0]["sha256"]), 64)

    def test_digest_stable_across_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "a.bin", b"aa")
            first = fileset.digest(tmp)
            os.utime(path, (1, 1))
            self.assertEqual(first, fileset.digest(tmp))

    def test_digest_changes_on_one_byte(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, "a.bin", b"aa")
            first = fileset.digest(tmp)
            with open(path, "wb") as handle:
                handle.write(b"ab")
            self.assertNotEqual(first, fileset.digest(tmp))

    def test_empty_directory_is_no_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(fileset.inspect(tmp)["status"], "NO_WEIGHTS")

    def test_excluded_patterns_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write(tmp, "model.bin", b"x")
            _write(tmp, "__pycache__/junk.pyc", b"y")
            _write(tmp, ".git/HEAD", b"z")
            files = [f["path"] for f in fileset.inspect(tmp)["proof"]["files"]]
            self.assertEqual(files, ["model.bin"])


if __name__ == "__main__":
    unittest.main()
