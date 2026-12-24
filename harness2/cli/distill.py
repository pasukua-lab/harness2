# Copyright 2026
# Licensed under the Apache License, Version 2.0
"""CLI for deterministic post-run dataset distillation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..distill import distill


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "distill":
        argv = argv[1:]
    parser = argparse.ArgumentParser(prog="harness distill", description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", choices=("sft", "tools", "dpo"), required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = distill(args.runs, args.out, args.format, args.policy, args.dry_run)
    except (OSError, ValueError, KeyError) as exc:
        print(f"distill failed: {exc}", file=sys.stderr)
        return 1
    print("DISTILLATION " + ("DRY RUN" if args.dry_run else "COMPLETE"))
    for key, value in manifest["counts"].items():
        print(f"{key}: {value}")
    print(f"dataset_sha256: {manifest['dataset_sha256']}")
    print(f"quarantine_sha256: {manifest['quarantine_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
