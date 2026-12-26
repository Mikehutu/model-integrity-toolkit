#!/usr/bin/env bash
# Reproduce the two blind spots and prove the gate catches what a structural
# hash misses. No model downloads: synthetic fixtures, ~1 KB each.
#
#   1. weightprobe 0.4.0 returns a digest for a partial snapshot, an empty
#      directory, and a diffusers repo with nested weights.
#   2. Flipping one tensor byte leaves the structural digest unchanged, and
#      `mit verify` fails closed on it.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PY="${PYTHON:-python3}"

echo "[1/5] pinned hashing engine"
if command -v uv >/dev/null 2>&1; then
  uv venv --quiet --python "$PY" "$WORK/wp"
  uv pip install --quiet --python "$WORK/wp/bin/python" "weightprobe==0.4.0"
else
  "$PY" -m venv "$WORK/wp"
  "$WORK/wp/bin/pip" install -q --disable-pip-version-check "weightprobe==0.4.0"
fi
WP="$WORK/wp/bin/weightprobe"
"$WP" --version

echo "[2/5] fixtures"
"$PY" "$ROOT/repro/make_fixtures.py" "$WORK/fixtures"

export PYTHONPATH="$ROOT/src"
MIT=("$PY" -m mit.cli --weightprobe "$WP")

fail=0
empty_digest=""
diffusers_digest=""

check() {
  local name="$1" want="$2" dir="$WORK/fixtures/$1"
  echo
  echo "--- $name ---"
  wp_out=$("$WP" hash "$dir" 2>&1); wp_rc=$?
  mit_out=$("${MIT[@]}" scan "$dir" 2>&1); mit_rc=$?

  printf 'weightprobe : exit=%s  %s\n' "$wp_rc" "$(printf '%s\n' "$wp_out" | head -1)"
  printf 'mit         : exit=%s  %s\n' "$mit_rc" "$(printf '%s\n' "$mit_out" | head -1)"

  if [ "$wp_rc" -ne 0 ]; then
    echo "  FAIL: weightprobe did not exit 0"
    fail=1
  fi
  if [ "$mit_rc" -ne 2 ]; then
    echo "  FAIL: mit did not fail closed (expected exit 2, got $mit_rc)"
    fail=1
  fi
  case "$mit_out" in
    *"$want"*) ;;
    *) echo "  FAIL: expected status $want"; fail=1 ;;
  esac

  local digest
  digest=$(printf '%s\n' "$wp_out" | awk '/weightprobe-hash-v2/{print $2}')
  case "$name" in
    empty_dir) empty_digest="$digest" ;;
    diffusers_no_index) diffusers_digest="$digest" ;;
  esac
}

check partial_2_of_48 INCOMPLETE
check empty_dir NO_WEIGHTS
check diffusers_no_index NESTED_LAYOUT

echo
echo "[3/5] empty-directory collision"
if [ -n "$empty_digest" ] && [ "$empty_digest" = "$diffusers_digest" ]; then
  echo "  PASS: a diffusers repo with real weights hashes to the empty-directory digest"
  echo "        $empty_digest"
else
  echo "  FAIL: digests differ (empty=$empty_digest diffusers=$diffusers_digest)"
  fail=1
fi

echo
echo "[4/5] payload tamper gate"
GOOD="$WORK/fixtures/complete_2_of_2"
STORE="$WORK/baseline.json"
SHARD="$GOOD/model-00002-of-00002.safetensors"

"${MIT[@]}" baseline "$GOOD" --store "$STORE" --host repro >/dev/null 2>&1 || {
  echo "  FAIL: baseline refused a complete snapshot"; fail=1; }

before=$("$WP" hash "$GOOD" 2>/dev/null | awk '/weightprobe-hash-v2/{print $2}')
"${MIT[@]}" verify "$GOOD" --store "$STORE" --host repro >/dev/null 2>&1; v1=$?

# flip the last byte of one shard
"$PY" - "$SHARD" <<'PYEOF'
import sys
path = sys.argv[1]
with open(path, "r+b") as fh:
    fh.seek(-1, 2)
    byte = fh.read(1)
    fh.seek(-1, 2)
    fh.write(bytes([byte[0] ^ 0xFF]))
PYEOF

after=$("$WP" hash "$GOOD" 2>/dev/null | awk '/weightprobe-hash-v2/{print $2}')
"${MIT[@]}" verify "$GOOD" --store "$STORE" --host repro >/dev/null 2>&1; v2=$?

echo "  structural digest before flip : $before"
echo "  structural digest after  flip : $after"
echo "  mit verify before flip        : exit $v1"
echo "  mit verify after  flip        : exit $v2"

if [ "$before" != "$after" ]; then
  echo "  NOTE: weightprobe digest changed with the payload (behaviour differs from 0.4.0)"
fi
if [ "$v1" -ne 0 ]; then echo "  FAIL: clean payload did not verify"; fail=1; fi
if [ "$v2" -ne 1 ]; then echo "  FAIL: tampered payload did not fail closed (expected 1)"; fail=1; fi
if [ "$before" = "$after" ] && [ "$v2" -eq 1 ]; then
  echo "  PASS: structural digest unchanged, payload gate caught the modified shard"
fi

echo
echo "[5/5] result"
if [ "$fail" -eq 0 ]; then
  echo "PASS: structural blind spots reproduced; payload tampering detected."
  exit 0
fi
echo "FAIL: at least one expectation was not met (see above)."
exit 1
