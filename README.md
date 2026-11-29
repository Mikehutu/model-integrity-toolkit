# model-integrity-toolkit (`mit`)

Completeness-aware baseline and verify gate for local model stores. Small, stdlib-only; it delegates hashing to a **pinned** `weightprobe` build.

**Why it exists.** `weightprobe hash` returns a plausible digest for a snapshot holding 2 of 48 shards, for an empty directory, and for diffusers repos whose weights sit in `transformer/`/`vae/`. A digest is therefore not a baseline. `mit` proves completeness from `model.safetensors.index.json` before it records anything, and fails closed when it cannot.

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
# hashing engine (pinned):
python3 -m venv ~/.venvs/wp-0.4.0 && ~/.venvs/wp-0.4.0/bin/pip install weightprobe==0.4.0
```

## Commands

```bash
# classify + hash one directory (read-only)
mit scan ~/.cache/huggingface/hub/models--org--name/snapshots/<sha>

# sweep declared roots: HF snapshots, materialised copies, GGUF, filesets
mit audit --roots ~/.cache/huggingface ~/models ~/.unsloth \
  --store ~/.hermes/model-integrity/baseline.json \
  --report ~/model-integrity-audit-$(hostname).md

# ONNX is opt-in until triaged
mit audit --roots ~/models --include-onnx --store … --report …

# record verified digests (skips incomplete / no-weight / nested layouts)
mit baseline ~/.cache/huggingface/hub/models--org--name/snapshots/<sha> \
  --store ~/.hermes/model-integrity/baseline.json

# verify against the store (path, else repo+sha on the same host)
mit verify ~/.cache/huggingface/hub/models--org--name/snapshots/<sha> \
  --store ~/.hermes/model-integrity/baseline.json

# prove the SERVED copy against the cached snapshot (materialised dirs, /hf binds)
mit verify ~/.cache/huggingface/kit/<sha>/model \
  --against ~/.cache/huggingface/hub/models--org--name/snapshots/<sha> --structured

mit report --store ~/.hermes/model-integrity/baseline.json
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | verified: complete snapshot, real digest, matches baseline |
| 1 | mismatch: digest differs |
| 2 | unverifiable: incomplete, no weights, nested-only, empty-digest collision, unreadable digest, or no baseline |

`2` is the important one. It is what stops a partial download from "verifying" against another partial download.

## Status classification

| Status | Meaning |
|---|---|
| `BASELINE` | complete per the index, weights at top level → digest meaningful |
| `INCOMPLETE` | fewer shards than the index declares → digest invalid |
| `NO_WEIGHTS` | no `.safetensors` → digest is the empty-dir constant |
| `NESTED_LAYOUT` | weights only in subdirectories → `hash` globs top level only |
| `NON_MODEL` | valid GGUF header declaring zero tensors (vocabulary/auxiliary file) — reported, not counted as a failure |

## Boundaries

- **Not a behavioural detector.** It cannot tell a poisoned-but-complete checkpoint from a clean one. Backdoors live in float values; only a trusted original plus a diff catches them. Activation scanning (`weightprobe scan`/`live-probe`) is MLX/Apple-Silicon only.
- **`inventory` HIGH is a signal.** Every `.py` trips it — Florence-2 and Laguna legitimately ship `trust_remote_code` code. Triage per repo.
- **Pinned engine.** `weightprobe` 0.4.0 fixed a `sign` bug that pinned none of the weights on ONNX/GGUF layouts; manifests from older releases are worthless.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The digest engine is stubbed in tests: they assert the gate's logic (what counts as verifiable, 1 vs 2), not weightprobe's hashing. Run `mit scan` on a real directory for the integration check.
