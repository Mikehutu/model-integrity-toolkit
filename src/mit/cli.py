"""mit — completeness-aware model-integrity gate.

Exit codes for `verify`:
    0  verified: complete snapshot, real digest, matches the baseline
    1  mismatch: digest differs from the recorded baseline
    2  unverifiable: incomplete, no weights, nested-only layout, empty-digest
       collision, digest unreadable, or no baseline on record
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys

from . import baseline as bl
from . import completeness, digest


def _host(explicit: str | None) -> str:
    return explicit or socket.gethostname()


def cmd_scan(args) -> int:
    state = completeness.inspect(args.path)
    digest_value = digest.hash_dir(state.path, args.weightprobe)
    empty = digest.empty_digest(args.weightprobe)
    inventory = digest.inventory(state.path, args.weightprobe)
    collision = bool(digest_value and empty and digest_value == empty)
    payload = {
        **state.as_dict(),
        "digest": digest_value,
        "empty_digest_collision": collision,
        "digest_valid": state.verifiable and not collision,
        "flagged": inventory.get("n_files_flagged"),
        "has_executable": inventory.get("has_executable"),
        "findings": [
            {"path": f.get("relative_path"), "severity": f.get("severity")}
            for f in inventory.get("findings", [])
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=1))
    else:
        shards = f"{state.weights_present}/{state.weights_expected or '?'}"
        print(f"{state.status:13s} {shards:8s} {state.repo or state.path}")
        print(f"  digest:  {digest_value or 'unreadable'}{'  (EMPTY COLLISION)' if collision else ''}")
        print(f"  flagged: {payload['flagged']}  executable: {payload['has_executable']}")
        for finding in payload["findings"]:
            print(f"    [{finding['severity']}] {finding['path']}")
    return 0 if payload["digest_valid"] else 2


def cmd_baseline(args) -> int:
    data = bl.load(args.store)
    host = _host(args.host)
    results = []
    worst = 0
    for path in args.paths:
        state = completeness.inspect(path)
        digest_value = digest.hash_dir(state.path, args.weightprobe)
        empty = digest.empty_digest(args.weightprobe)
        if not state.verifiable or not digest_value or digest_value == empty:
            results.append({"path": state.path, "status": state.status, "recorded": False})
            worst = 2
            continue
        entry = bl.make_entry(host, state, digest_value, digest.inventory(state.path, args.weightprobe))
        action = bl.upsert(data, entry)
        results.append({"path": state.path, "status": state.status, "recorded": True, "action": action})
    bl.save(args.store, data)
    if args.json:
        print(json.dumps({"store": args.store, "results": results}, indent=1))
    else:
        for r in results:
            print(f"{'RECORDED' if r['recorded'] else 'SKIPPED '} {r['status']:13s} {r['path']}")
        print(f"store: {os.path.expanduser(args.store)}")
    return worst


def cmd_verify(args) -> int:
    state = completeness.inspect(args.path)
    host = _host(args.host)

    if not state.verifiable:
        print(f"UNVERIFIABLE {state.status}: {state.path} "
              f"({state.weights_present}/{state.weights_expected or '?'} shards)", file=sys.stderr)
        return 2

    digest_value = digest.hash_dir(state.path, args.weightprobe)
    if not digest_value:
        print(f"UNVERIFIABLE digest unreadable: {state.path}", file=sys.stderr)
        return 2
    if digest_value == digest.empty_digest(args.weightprobe):
        print(f"UNVERIFIABLE empty-digest collision: {state.path}", file=sys.stderr)
        return 2

    if args.against:
        other = completeness.inspect(args.against)
        if not other.verifiable:
            print(f"UNVERIFIABLE baseline {other.status}: {args.against}", file=sys.stderr)
            return 2
        other_digest = digest.hash_dir(other.path, args.weightprobe)
        if args.structured:
            ok, detail = digest.verify_against_dir(state.path, other.path, args.weightprobe)
            if not ok:
                print(f"MISMATCH structured diff: {detail}", file=sys.stderr)
                return 1
        if other_digest != digest_value:
            print(f"MISMATCH {digest_value} != {other_digest}", file=sys.stderr)
            return 1
        print(f"MATCH {digest_value}  {state.path} == {other.path}")
        return 0

    if not args.store:
        print("verify needs --store or --against", file=sys.stderr)
        return 2
    data = bl.load(args.store)
    entry = bl.find(data, host, state.path, state.repo, state.sha)
    if not entry:
        print(f"UNVERIFIABLE no baseline recorded for {state.path}", file=sys.stderr)
        return 2
    if entry.get("digest") != digest_value:
        print(f"MISMATCH recorded {entry.get('digest')} != live {digest_value}", file=sys.stderr)
        return 1
    print(f"MATCH {digest_value}  {state.path} (baseline {entry.get('recorded_at', '')[:10]})")
    return 0


def cmd_report(args) -> int:
    data = bl.load(args.store)
    print(bl.to_markdown(data))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mit", description="Model integrity: completeness-aware baseline + verify")
    parser.add_argument("--weightprobe", default=None, help="path to the weightprobe binary")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="classify + hash one directory (read-only)")
    scan.add_argument("path")
    scan.add_argument("--json", action="store_true")
    scan.set_defaults(func=cmd_scan)

    base = sub.add_parser("baseline", help="record verified digests in the store")
    base.add_argument("paths", nargs="+")
    base.add_argument("--store", default="~/.hermes/model-integrity/baseline.json")
    base.add_argument("--host", default=None)
    base.add_argument("--json", action="store_true")
    base.set_defaults(func=cmd_baseline)

    verify = sub.add_parser("verify", help="verify a directory against a store or another directory")
    verify.add_argument("path")
    verify.add_argument("--store", default=None)
    verify.add_argument("--against", default=None, help="reference directory (e.g. the hub snapshot)")
    verify.add_argument("--structured", action="store_true", help="also run weightprobe verify --baseline")
    verify.add_argument("--host", default=None)
    verify.set_defaults(func=cmd_verify)

    report = sub.add_parser("report", help="markdown table of the baseline store")
    report.add_argument("--store", default="~/.hermes/model-integrity/baseline.json")
    report.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
