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

from . import audit as audit_mod
from . import baseline as bl
from . import completeness, digest, payload as payload_mod


def _host(explicit: str | None) -> str:
    return explicit or socket.gethostname()


def cmd_scan(args) -> int:
    state = completeness.inspect(args.path)
    digest_value = digest.hash_dir(state.path, args.weightprobe)
    empty = digest.empty_digest(args.weightprobe)
    inventory = digest.inventory(state.path, args.weightprobe)
    collision = bool(digest_value and empty and digest_value == empty)
    payload_files = payload_mod.hash_files(state.path)
    payload_digest = payload_mod.digest(payload_files) if payload_files else None
    payload = {
        **state.as_dict(),
        "digest": digest_value,
        "empty_digest_collision": collision,
        "digest_valid": bool(state.verifiable and digest_value and not collision),
        "payload_digest": payload_digest,
        "payload_files": len(payload_files),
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
        print(f"  payload: {payload_digest or 'none'}  ({len(payload_files)} weight files)")
        print(f"  flagged: {payload['flagged']}  executable: {payload['has_executable']}")
        for finding in payload["findings"]:
            print(f"    [{finding['severity']}] {finding['path']}")
    return 0 if payload["digest_valid"] else 2


def cmd_baseline(args) -> int:
    try:
        data = bl.load(args.store)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"UNVERIFIABLE corrupt store {args.store}: {exc}", file=sys.stderr)
        return 2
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
        payload_files = payload_mod.hash_files(state.path)
        payload_record = {
            "kind": "sha256-files",
            "digest": payload_mod.digest(payload_files),
            "files": payload_files,
        }
        entry = bl.make_entry(
            host, state, digest_value,
            digest.inventory(state.path, args.weightprobe),
            payload=payload_record,
        )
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
    host = _host(args.host)
    target_path = os.path.abspath(os.path.expanduser(args.path))

    # Non-HF artifacts (gguf, onnx, fileset, diffusers) recorded by `mit audit` can be
    # verified against --store using the format adapter recorded in the baseline entry.
    if args.store and not args.against:
        try:
            data = bl.load(args.store)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"UNVERIFIABLE corrupt store {args.store}: {exc}", file=sys.stderr)
            return 2
        entry = bl.find(data, host, target_path, None, None)
        if entry and entry.get("format") and entry.get("format") != "hf":
            fmt = entry["format"]
            result = audit_mod.inspect_artifact(target_path, fmt, args.weightprobe)
            if not result.get("digest_valid"):
                print(f"UNVERIFIABLE {result.get('status')}: {target_path}", file=sys.stderr)
                return 2
            if entry.get("digest") != result.get("digest"):
                print(
                    f"MISMATCH recorded {entry.get('digest')} != live {result.get('digest')}",
                    file=sys.stderr,
                )
                return 1
            recorded_payload = entry.get("payload")
            if recorded_payload:
                live_payload = payload_mod.hash_files(target_path)
                payload_ok, payload_changes = payload_mod.compare(
                    recorded_payload.get("files") or {}, live_payload
                )
                if not payload_ok:
                    print(f"MISMATCH payload: {payload_changes}", file=sys.stderr)
                    return 1
            print(f"MATCH {result.get('digest')}  {target_path} ({fmt})")
            return 0

    state = completeness.inspect(args.path)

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
        if not other_digest or other_digest == digest.empty_digest(args.weightprobe):
            print(f"UNVERIFIABLE baseline digest unreadable: {args.against}", file=sys.stderr)
            return 2
        live_payload = payload_mod.hash_files(state.path)
        other_payload = payload_mod.hash_files(other.path)
        payload_ok, payload_changes = payload_mod.compare(other_payload, live_payload)
        if not payload_ok:
            print(f"MISMATCH payload: {payload_changes}", file=sys.stderr)
            return 1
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
    try:
        data = bl.load(args.store)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"UNVERIFIABLE corrupt store {args.store}: {exc}", file=sys.stderr)
        return 2
    entry = bl.find(data, host, state.path, state.repo, state.sha)
    if not entry:
        print(f"UNVERIFIABLE no baseline recorded for {state.path}", file=sys.stderr)
        return 2
    if entry.get("digest") != digest_value:
        print(f"MISMATCH recorded {entry.get('digest')} != live {digest_value}", file=sys.stderr)
        return 1
    recorded_payload = entry.get("payload")
    live_payload = payload_mod.hash_files(state.path)
    if recorded_payload:
        payload_ok, payload_changes = payload_mod.compare(
            recorded_payload.get("files") or {}, live_payload
        )
        if not payload_ok:
            print(f"MISMATCH payload: {payload_changes}", file=sys.stderr)
            return 1
        print(f"MATCH {digest_value} payload {payload_mod.digest(live_payload)[:16]}  "
              f"{state.path} (baseline {entry.get('recorded_at', '')[:10]})")
        return 0
    print(f"MATCH {digest_value}  {state.path} "
          f"(structural only: baseline {entry.get('recorded_at', '')[:10]} has no payload hashes)")
    return 0


def cmd_report(args) -> int:
    try:
        data = bl.load(args.store)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"UNVERIFIABLE corrupt store {args.store}: {exc}", file=sys.stderr)
        return 2
    print(bl.to_markdown(data))
    return 0


def cmd_audit(args) -> int:
    host = _host(args.host)
    artifacts = list(audit_mod.discover(args.roots, include_onnx=args.include_onnx,
                                       exclude=tuple(args.exclude)))
    try:
        data = bl.load(args.store)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"UNVERIFIABLE corrupt store {args.store}: {exc}", file=sys.stderr)
        return 2
    rows = []
    recorded = 0
    for path, fmt in artifacts:
        result = audit_mod.inspect_artifact(path, fmt, args.weightprobe)
        row = {
            "path": os.path.abspath(path),
            "format": result["format"],
            "status": result["status"],
            "bytes": result["bytes"],
            "digest": result["digest"],
            "digest_valid": result["digest_valid"],
            "repo": result.get("repo"),
            "sha": result.get("sha"),
            "inventory": result.get("inventory") or {},
        }
        rows.append(row)
        if row["digest_valid"]:
            payload_record = None
            if not getattr(args, "no_payload", False):
                files = payload_mod.hash_files(row["path"])
                payload_record = {
                    "kind": "sha256-files",
                    "digest": payload_mod.digest(files),
                    "files": files,
                }
                row["payload_digest"] = payload_record["digest"]
            entry = bl.record(
                host=host, path=row["path"], fmt=row["format"], status=row["status"],
                proof=result["proof"], digest=row["digest"], bytes_=row["bytes"],
                repo=row["repo"], sha=row["sha"], inventory=row["inventory"],
                payload=payload_record,
            )
            bl.upsert(data, entry)
            recorded += 1
    bl.save(args.store, data)

    markdown = audit_mod.to_markdown(host, rows, recorded)
    if args.report:
        report_path = os.path.expanduser(args.report)
        try:
            parent = os.path.dirname(report_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as handle:
                handle.write(markdown)
        except OSError as exc:
            print(f"ERROR cannot write report {args.report}: {exc}", file=sys.stderr)
            return 2

    if args.json:
        print(json.dumps({"host": host, "recorded": recorded, "rows": rows}, indent=1))
    else:
        print(markdown)

    unverifiable = sum(
        1 for row in rows if not row["digest_valid"] and row["status"] != "NON_MODEL"
    )
    if args.strict and unverifiable:
        print(f"STRICT: {unverifiable} unverifiable artifact(s)", file=sys.stderr)
        return 2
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

    audit = sub.add_parser("audit", help="sweep roots, record provable artifacts, write a report")
    audit.add_argument("--roots", nargs="+", required=True)
    audit.add_argument("--store", default="~/.hermes/model-integrity/baseline.json")
    audit.add_argument("--report", default=None)
    audit.add_argument("--host", default=None)
    audit.add_argument("--include-onnx", action="store_true")
    audit.add_argument("--payload", action="store_true",
                       help="hash weight bytes (enabled by default; kept for compatibility)")
    audit.add_argument("--no-payload", action="store_true",
                       help="skip per-file SHA-256 payload hashing (structural digest only)")
    audit.add_argument("--exclude", action="append", default=[])
    audit.add_argument("--strict", action="store_true")
    audit.add_argument("--json", action="store_true")
    audit.set_defaults(func=cmd_audit)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
