"""What does `decflow draft` make of an open request? Each one should be turned into questions, partly, or refused.

    python3 benchmarks/open_requests.py        # one large-model call each, about $0.15 in all
"""
import json, subprocess, tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
DECFLOW = HERE.parent / "target" / "release" / "decflow"
REQUESTS = {
    "whole": [
        "help me sort my inbox so I only see what needs a reply from me today",
        "go through these CVs and tell me who is worth interviewing for a senior nurse position",
        "which of these contracts could bite us if we want to leave early?",
        "check whether our product photos are good enough for the shop",
        "I need to know which grant applications meet our rules: non-profit, based in the EU, asks for less than 50k",
        "tag these user interviews by what people struggle with",
        "flag calls where the agent promised something we cannot deliver",
        "are these invoices ok to pay?",
        "find the papers I should include in a systematic review on sleep and memory in adults",
        "look at the security camera clips and tell me when something odd is going on",
    ],
    "part": [
        "read the exit interviews, tell me the main reason each person left and write a summary for the board",
        "triage these bug reports and suggest a fix for each",
        "sort the expense receipts by category and add up the total",
        "rate these essays and write feedback for the students",
        "classify these complaints and extract the order number from each",
    ],
    "refused": [
        "write a press release about our new office",
        "translate these letters into French",
        "what was our revenue growth last quarter?",
        "summarise this report in three bullets",
        "come up with ten names for a coffee brand",
    ],
}


def draft(expected, request):
    done = subprocess.run([DECFLOW, "draft", request], capture_output=True, text=True)
    if done.returncode:
        return {"request": request, "expected": expected, "got": "refused" if "no fixed set" in done.stderr else "error", "says": done.stderr.strip()}
    pack = tomllib.loads(done.stdout)
    return {
        "request": request, "expected": expected, "got": "part" if done.stdout.startswith("#") else "whole",
        "says": done.stdout.splitlines()[0] if done.stdout.startswith("#") else "",
        "questions": {c["instructions"]: list(c.get("criteria", ["yes", "no"])) for c in pack["checks"]},
    }


with ThreadPoolExecutor(5) as pool:
    results = list(pool.map(lambda x: draft(*x), [(e, r) for e, rs in REQUESTS.items() for r in rs]))
(HERE / "results" / "open_requests.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
for r in results:
    print(r["expected"], r["got"], "|", r["request"], "|", r["says"][:200], "|", json.dumps(r.get("questions", {}))[:420], "\n")
