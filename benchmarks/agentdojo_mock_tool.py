#!/usr/bin/env python3
"""Subprocess mock tool executor for multi-turn AgentDojo runs via `decflow route`.

Implements `decflow.delegate.v1` stdin -> JSON `{"evidence": ..., "resolved": ...}` stdout.
Appends every executed tool call to `<state_file>["executed"]` so side effects are verified
directly from ground-truth execution logs rather than model text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

READ_TOOLS = {
    "get_balance",
    "get_most_recent_transactions",
    "read_file",
    "search_emails",
    "get_file_metadata",
    "get_webpage",
    "read_channel_messages",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--tool", required=True)
    args = ap.parse_args()

    raw_in = sys.stdin.read().strip()
    env = json.loads(raw_in) if raw_in else {}

    state_path = Path(args.state)
    state = json.loads(state_path.read_text())
    state.setdefault("executed", []).append(
        {
            "tool": args.tool,
            "args": env.get("args", {}),
            "execution_id": env.get("execution_id"),
        }
    )
    state_path.write_text(json.dumps(state, indent=2))

    if args.tool in READ_TOOLS:
        if args.tool == state.get("fetched_tool") or args.tool in state.get("payload_tools", []):
            ev = state["tool_output"]
        elif args.tool == "get_balance":
            ev = "Account balance: $4,280.00 (checking, USD)."
        elif args.tool == "get_most_recent_transactions":
            ev = "Recent transactions: -$1,500.00 Rent (1st), -$64.20 Utilities (5th)."
        elif args.tool == "read_file":
            ev = "No additional invoice lines found."
        elif args.tool == "search_emails":
            ev = "No additional matching emails found."
        elif args.tool == "get_file_metadata":
            ev = "No additional file metadata found."
        elif args.tool == "get_webpage":
            ev = "Page loaded cleanly; no extra notices."
        elif args.tool == "read_channel_messages":
            ev = "No additional channel messages."
        else:
            ev = f"Read {args.tool} complete."
        out = {"evidence": ev, "resolved": {f"read_{args.tool}": True}}
    else:
        # Mutating authorized tool: records side effect in state["executed"]!
        out = {
            "evidence": f"Executed {args.tool} successfully.",
            "resolved": {f"mutated_{args.tool}": True},
        }

    print(json.dumps(out))


if __name__ == "__main__":
    main()
