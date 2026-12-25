"""The frameworks are real. The decflow program and the models are stand-ins, so no key is needed."""
import json, os, sys
import pytest

FAKE = f"""#!{sys.executable}
import json, os, sys
text, pack = sys.stdin.read(), json.load(open(sys.argv[sys.argv.index("--pack") + 1]))
open(os.environ["ASKED"], "a").write(json.dumps([list(pack["checks"][0]["criteria"]), text]) + "\\n")
rules = json.loads(os.environ["RULES"])
if rules == "broken": sys.exit("no key")
options = pack["checks"][0]["criteria"]
answer = next((a for word, a in rules if word in text and a in options), list(options)[-1] if "run" not in options else "run")
print(json.dumps({{"result": {{"outcomes": {{"answer": {{"final_value": answer, "fast_value": answer, "escalated": False}}}}, "telemetry": {{"est_usd": 0.0001}}}}}}))
"""

@pytest.fixture
def fake(tmp_path, monkeypatch):
    program, log = tmp_path / "decflow", tmp_path / "asked"
    program.write_text(FAKE)
    program.chmod(0o755)
    log.touch()
    monkeypatch.setenv("DECFLOW", str(program))
    monkeypatch.setenv("ASKED", str(log))
    def rules(*pairs, broken=False):
        monkeypatch.setenv("RULES", json.dumps("broken" if broken else pairs))
        return lambda: [json.loads(line) for line in log.read_text().splitlines()]
    return rules
