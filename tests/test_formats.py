"""Task 1: format detection must route each artifact to the right adapter.

Detection is by artifact shape, not by directory convention alone: a served copy
of a sharded model has no `snapshots/` path segment but is still an HF-layout
artifact, so shard filenames must also select the HF adapter.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from mit.formats import detect


class DetectTests(unittest.TestCase):
    def test_gguf_file(self) -> None:
        self.assertEqual(detect("/models/foo.gguf"), "gguf")

    def test_onnx_file(self) -> None:
        self.assertEqual(detect("/models/foo.onnx"), "onnx")

    def test_hub_snapshot_directory(self) -> None:
        path = "/hub/models--org--name/snapshots/abc123"
        self.assertEqual(detect(path), "hf")

    def test_served_sharded_copy_is_hf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "model-00001-of-00039.safetensors"), "wb").close()
            open(os.path.join(tmp, "config.json"), "w").close()
            self.assertEqual(detect(tmp), "hf")

    def test_index_json_selects_hf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "model.safetensors.index.json"), "w").close()
            self.assertEqual(detect(tmp), "hf")

    def test_plain_directory_is_fileset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "README.md"), "w").close()
            self.assertEqual(detect(tmp), "fileset")

    def test_unknown_file_is_fileset(self) -> None:
        self.assertEqual(detect("/models/weights.bin"), "fileset")

    def test_uppercase_extension(self) -> None:
        self.assertEqual(detect("/models/FOO.GGUF"), "gguf")


if __name__ == "__main__":
    unittest.main()
