"""Regression tests pinning isolated gemini-4-hydrogen-high audit findings."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mit import cli, completeness, payload
from mit.formats import onnx


def test_corrupt_empty_bracket_and_decoy_hf_indexes_fail_closed(tmp_path: Path) -> None:
    # 1. Corrupt index JSON must be INCOMPLETE, not BASELINE.
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "model-00001-of-00048.safetensors").write_bytes(b"data")
    (corrupt / "model.safetensors.index.json").write_text("{corrupt", encoding="utf-8")
    assert completeness.inspect(str(corrupt)).status == completeness.INCOMPLETE

    # 2. Empty weight_map must be INCOMPLETE.
    empty_map = tmp_path / "empty_map"
    empty_map.mkdir()
    (empty_map / "model-00001-of-00002.safetensors").write_bytes(b"data")
    (empty_map / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    assert completeness.inspect(str(empty_map)).status == completeness.INCOMPLETE

    # 3. Bracket glob metacharacters in directory name must still read index.
    bracket = tmp_path / "model[v1]"
    bracket.mkdir()
    (bracket / "model-00001-of-00002.safetensors").write_bytes(b"data")
    (bracket / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert completeness.inspect(str(bracket)).status == completeness.INCOMPLETE

    # 4. Decoy filename matching shard count must be INCOMPLETE.
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "model-00001-of-00002.safetensors").write_bytes(b"data")
    (decoy / "decoy.safetensors").write_bytes(b"decoy")
    (decoy / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    assert completeness.inspect(str(decoy)).status == completeness.INCOMPLETE

    # 5. Broken symlink shard must not be counted as present.
    broken = tmp_path / "broken_link"
    broken.mkdir()
    os.symlink(tmp_path / "does_not_exist.safetensors", broken / "model.safetensors")
    assert completeness.inspect(str(broken)).status == completeness.NO_WEIGHTS


def test_onnx_hashes_external_data_and_blocks_traversal(tmp_path: Path) -> None:
    ext = tmp_path / "w.onnx_data"
    ext.write_bytes(b"original-weights")
    graph = tmp_path / "m.onnx"
    graph.write_bytes(b"\x08\x08location:w.onnx_data\x00")

    info = onnx.inspect(str(graph))
    assert info["status"] == "BASELINE"
    d1 = onnx.digest(str(graph))

    ext.write_bytes(b"tampered-weights")
    d2 = onnx.digest(str(graph))
    assert d1 != d2

    trav = tmp_path / "trav.onnx"
    trav.write_bytes(b"\x08\x08location:../../../../etc/passwd\x00")
    trav_info = onnx.inspect(str(trav))
    assert trav_info["status"] == "INCOMPLETE"
    assert trav_info["proof"]["unsafe_external"]


def test_payload_hashes_single_files_and_ckpt(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00")
    single = payload.hash_files(str(gguf))
    assert "model.gguf" in single

    ckpt_dir = tmp_path / "ckpt_model"
    ckpt_dir.mkdir()
    (ckpt_dir / "weights.ckpt").write_bytes(b"ckpt-bytes")
    assert "weights.ckpt" in payload.hash_files(str(ckpt_dir))


def test_cli_scan_missing_weightprobe_corrupt_store_and_audit_verify_onnx(tmp_path: Path) -> None:
    # Corrupt store exits 2 cleanly instead of traceback.
    bad_store = tmp_path / "corrupt.json"
    bad_store.write_text("{not-json", encoding="utf-8")
    assert cli.main(["report", "--store", str(bad_store)]) == 2

    # Missing weightprobe exits 2 on scan.
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"abc")
    assert cli.main(["--weightprobe", "/nonexistent/weightprobe", "scan", str(snap)]) == 2

    # audit -> verify round trip on ONNX with external data + tamper detection.
    root = tmp_path / "root"
    root.mkdir()
    ext = root / "w.onnx_data"
    ext.write_bytes(b"good-data")
    model = root / "net.onnx"
    model.write_bytes(b"\x08\x08location:w.onnx_data\x00")
    store = tmp_path / "store.json"
    report_path = tmp_path / "nested_report_dir" / "report.md"

    rc_audit = cli.main(
        [
            "audit",
            "--roots",
            str(root),
            "--include-onnx",
            "--store",
            str(store),
            "--report",
            str(report_path),
        ]
    )
    assert rc_audit == 0
    assert report_path.exists()
    assert cli.main(["verify", str(model), "--store", str(store)]) == 0

    ext.write_bytes(b"tampered-data")
    assert cli.main(["verify", str(model), "--store", str(store)]) == 1
