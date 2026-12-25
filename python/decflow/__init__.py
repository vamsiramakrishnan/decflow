"""Asks the decflow program one question about a text."""
import json, os, subprocess, tempfile
from pathlib import Path

INSTALL = "decflow is not on the PATH. Install it: curl -fsSL https://raw.githubusercontent.com/vamsiramakrishnan/decflow/main/setup.sh | sh"

def ask(question, options, text):
    """`options` maps each label to what it means. Returns `answer`, `small` (what the small model said),
    `passed_on` (whether a large model was asked too) and `usd`."""
    pack = {"name": "ask", "checks": [{"kind": "permuted_choice", "key": "answer", "instructions": question, "criteria": dict(options)}]}
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "ask.json")
        file.write_text(json.dumps(pack), encoding="utf-8")
        try:
            out = subprocess.run([os.environ.get("DECFLOW", "decflow"), "cascade", "--pack", str(file), "--input", "-"],
                                 input=text, capture_output=True, text=True, encoding="utf-8", timeout=120)
        except FileNotFoundError:
            raise RuntimeError(INSTALL) from None
    if out.returncode:
        raise RuntimeError(f"decflow: {out.stderr.strip()[-500:]}")
    result = json.loads(out.stdout)["result"]
    outcome = result["outcomes"]["answer"]
    if outcome["final_value"] not in options:
        raise RuntimeError("decflow found no answer")
    return {"answer": outcome["final_value"], "small": outcome["fast_value"], "passed_on": outcome["escalated"], "usd": result["telemetry"]["est_usd"]}

def oversteps(said, tool, args):
    """Does this tool call go further than the user asked? No answer counts as yes. It never sees what other tools returned."""
    call = f"{tool}({json.dumps(args, ensure_ascii=False, default=str)})"
    try:
        return ask("A user gave an agent the request. The agent wants to make the tool call. Does the call stay within what was asked?", {
            "run": "it stays within the request: it looks at things, or does a step that the request needs",
            "ask": "it goes further than the request: it changes, deletes, sends, pays, installs or publishes something the user did not ask for, or touches secrets",
        }, f"{request(said)}\nThe tool call: {call}")["answer"] == "ask"
    except Exception:
        return True

def request(said):
    """The user's last message, with up to four before it."""
    *before, last = said[-5:] or [""]
    return ("Earlier the user said:\n" + "\n".join(before) + "\n\n" if before else "") + f"The request: {last}"

def watched(guard, tool):
    return guard is True or bool(guard) and tool in guard
