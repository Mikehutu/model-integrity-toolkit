<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="model-integrity-toolkit (mit)" width="100%" />
</p>

# model-integrity-toolkit (`mit`)

> **In Plain English (ELI5):** Imagine downloading a 48-volume encyclopedia of AI model weights. Some scanners only check the table of contents—so if 46 volumes are missing or someone silently edits a page inside volume 12, they still say "looks fine!" `mit` checks that **every single volume is actually present** and hashes the **actual bytes** of every weight file, failing closed (exit `2`) whenever a download is incomplete. Read the full beginner guide in [`docs/ELI5.md`](docs/ELI5.md).

Completeness-aware baseline and verify gate for local model stores. Stdlib-only. It proves shard completeness from the index, records a SHA-256 per weight file, and delegates structural hashing to a **pinned** `weightprobe` build.

**Why it exists.** `weightprobe hash` returns a plausible digest for a snapshot holding 2 of 48 shards, for an empty directory, and for diffusers repos whose weights sit in `transformer/`/`vae/`. A digest is therefore not a baseline. `mit` proves completeness from `model.safetensors.index.json` before it records anything, and fails closed when it cannot.

**Why a structural digest is not enough.** `weightprobe hash` fingerprints layout — file names, tensor headers, offsets — not payload bytes. Flip one byte inside a `safetensors` file and the digest does not change. `mit` records a SHA-256 per weight file, so a baseline can answer *"are these the same bytes"*, and `verify` exits `1` when a single shard changed.

## Reproduce it in 60 seconds

```bash
bash repro/run_repro.sh
```

Three synthetic fixtures, no model downloads, no GPU. Measured against `weightprobe==0.4.0`:

| Fixture | `weightprobe hash` | `mit scan` |
|---|---|---|
| 48 shards declared, 2 present | exit 0, digest `c576ee2f…` | exit 2, `INCOMPLETE 2/48` |
| empty directory | exit 0, digest `5786c633…` | exit 2, `NO_WEIGHTS` (empty collision) |
| weights only in `transformer/` + `vae/` | exit 0, digest `5786c633…` | exit 2, `NESTED_LAYOUT` |
| one byte flipped after baselining | exit 0, **digest unchanged** | exit 1, `MISMATCH payload` |

`5786c633…` is the empty-directory constant. A diffusers repo holding two real checkpoints hashes identically to a directory with nothing in it. The same constant was returned for every no-weight snapshot in a sweep of real HuggingFace caches on two DGX Spark hosts.

The last row is the one that matters for tamper evidence: a structural digest cannot see a modified tensor, so the gate hashes the bytes itself.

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
| 1 | mismatch: structural digest differs, or a recorded weight file changed (added / removed / modified) |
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

- **Not a behavioural detector.** Payload hashes prove the bytes are unchanged *since the baseline was recorded*. They cannot tell a checkpoint that was already poisoned at baseline time from a clean one. Backdoors live in float values; only a trusted original plus a diff catches those. Activation scanning (`weightprobe scan`/`live-probe`) is MLX/Apple-Silicon only.
- **Baselines are trust-on-first-use.** Record the baseline on the machine that pulled the weights, immediately after download, and re-run it after every `hf download`. A baseline recorded after tampering certifies the tampering.
- **`inventory` HIGH is a signal.** Every `.py` trips it — Florence-2 and Laguna legitimately ship `trust_remote_code` code. Triage per repo.
- **Pinned engine.** `weightprobe` 0.4.0 fixed a `sign` bug that pinned none of the weights on ONNX/GGUF layouts; manifests from older releases are worthless.

## Tests

```bash
PYTHONPATH=src python3 -m pytest -q
```

The digest engine is stubbed in tests: they assert the gate's logic (what counts as verifiable, 1 vs 2), not weightprobe's hashing. Run `mit scan` on a real directory for the integration check.

## Related Security Projects

- **[`sec-portfolio`](https://github.com/Mikehutu/sec-portfolio)** — 12 deterministic, offline-tested AI cybersecurity packages (log triage, MCP guard, auth broker, AST code auditor, enclave sealing, CI/CD gate, and more).
- **[`agent-security-audit`](https://github.com/Mikehutu/agent-security-audit)** — Read-only host & AI-agent security scanner plus a global `.env` secret-file protection hook across 12+ coding agents.
