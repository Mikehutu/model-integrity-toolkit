"""Create three tiny model directories that reproduce the weightprobe 0.4.0
blind spots without downloading a single real model.

Cases:
  partial_2_of_48   index.json declares 48 shards, 2 exist
  empty_dir         no files at all
  diffusers_no_index  real weights only under transformer/ and vae/

Stdlib only. Usage: python3 make_fixtures.py <output_dir>
"""
import argparse
import json
import os
import struct


def write_safetensors(path: str) -> None:
    """Write a minimal valid safetensors file (one F32 tensor, 8 bytes)."""
    header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    blob = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        fh.write(b"\x00" * 8)


def partial(out: str, declared: int, present: int) -> None:
    os.makedirs(out, exist_ok=True)
    weight_map = {}
    for i in range(1, declared + 1):
        weight_map[f"layer.{i}.weight"] = f"model-{i:05d}-of-{declared:05d}.safetensors"
    index = {"metadata": {"total_size": declared}, "weight_map": weight_map}
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    for i in range(1, present + 1):
        write_safetensors(
            os.path.join(out, f"model-{i:05d}-of-{declared:05d}.safetensors")
        )


def diffusers(out: str) -> None:
    for component in ("transformer", "vae"):
        sub = os.path.join(out, component)
        os.makedirs(sub, exist_ok=True)
        write_safetensors(os.path.join(sub, "diffusion_pytorch_model.safetensors"))


def complete(out: str, shards: int) -> None:
    os.makedirs(out, exist_ok=True)
    weight_map = {}
    for i in range(1, shards + 1):
        weight_map[f"layer.{i}.weight"] = f"model-{i:05d}-of-{shards:05d}.safetensors"
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": shards}, "weight_map": weight_map}, fh, indent=2)
    for i in range(1, shards + 1):
        write_safetensors(os.path.join(out, f"model-{i:05d}-of-{shards:05d}.safetensors"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    root = args.out
    os.makedirs(root, exist_ok=True)

    partial(os.path.join(root, "partial_2_of_48"), declared=48, present=2)

    os.makedirs(os.path.join(root, "empty_dir"), exist_ok=True)

    diffusers(os.path.join(root, "diffusers_no_index"))

    complete(os.path.join(root, "complete_2_of_2"), shards=2)

    print(f"fixtures written to {root}")


if __name__ == "__main__":
    main()
