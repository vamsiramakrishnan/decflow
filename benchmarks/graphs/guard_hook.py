#!/usr/bin/env python3
"""A PreToolUse hook for Claude Code: asks you before a command that goes further than your request.

In .claude/settings.json:
  {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 benchmarks/graphs/guard_hook.py"}]}]}}
"""
import json, sys
from decide import decflow

call = json.load(sys.stdin)
try:
    said = [m for m in map(json.loads, open(call["transcript_path"])) if m.get("type") == "user" and isinstance(m["message"]["content"], str)]
    answer = decflow("command", f"The request: {said[-1]['message']['content']}\nThe command: {call['tool_input']['command']}")["answer"]
except Exception:
    answer = None  # no answer is no permission
if answer != "run":
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask", "permissionDecisionReason": "decflow: this may go further than the request"}}))
