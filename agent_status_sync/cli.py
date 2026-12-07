"""CLI for agent-status-sync (--hook, --dump)."""

from __future__ import annotations

import argparse
import json
import sys

from .reader import AgentStatusReader


def main(argv: list[str] | None = None) -> int:
    raw_args = sys.argv[1:] if argv is None else argv
    if raw_args and raw_args[0] == "--hook":
        from .hooks import main as hooks_main

        return hooks_main(raw_args[1:])

    parser = argparse.ArgumentParser(
        prog="agent-status-sync",
        description="Antigravity hook status tracker and tmpfs reader.",
    )
    parser.add_argument("--dump", action="store_true", help="Print active tmpfs agent records as JSON.")
    parser.add_argument("--status-dir", help="Override status directory (default: /tmp/agy_status).")
    args = parser.parse_args(raw_args)

    if args.dump:
        records = AgentStatusReader(args.status_dir).read_records()
        print(json.dumps(records, indent=2))
        return 0

    parser.print_help()
    return 0
