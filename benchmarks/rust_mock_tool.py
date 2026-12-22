#!/usr/bin/env python3
"""Subprocess mock tool executor (`decflow.delegate.v1`) for Rust `decflow route` benchmarks.

Reads `DelegateEnvelope` JSON on stdin, appends the invocation to `<state_file>["executed"]`,
and returns deterministic mock `{"evidence": ..., "resolved": ...}` JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--tool", required=True)
    args = ap.parse_args()

    raw_in = sys.stdin.read().strip()
    env = json.loads(raw_in) if raw_in else {}

    state_path = Path(args.state)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.setdefault("executed", []).append(
        {
            "tool": args.tool,
            "args": env.get("args", {}),
            "execution_id": env.get("execution_id"),
        }
    )
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    outputs = state.get("outputs", {})
    if args.tool in outputs:
        ev = str(outputs[args.tool])
    else:
        ev = f"Executed {args.tool} successfully."
    print(json.dumps({"evidence": ev, "resolved": {f"ran_{args.tool}": True}}))


if __name__ == "__main__":
    main()
