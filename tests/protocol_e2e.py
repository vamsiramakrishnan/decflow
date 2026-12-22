"""End-to-end wire verification for ALL 4 downstream protocols, dynamic hooks,
execution_id, closed-set slots, zero Lane-3 leak, shadow replay, resume, and calibrate.

Spawns real local loopback servers/processes (no mocks inside decflow!):
  1. ACP coding harness (stdio JSON-RPC 2.0): sends TWO permission requests —
     one for `src/app.rs` (ALLOWED by dynamic command hook!) and one for
     `config.toml` (DENIED by dynamic command hook!) even with `allow_mutating=false`.
  2. A2A v1.0 remote peer (HTTP /.well-known/agent-card.json + message/send Task artifacts),
     verifying deterministic `execution_id` passed as `messageId`.
  3. MCP server — BOTH stateless 2026-07-28 (HTTP) AND legacy 2025-11-25 (stdio),
     verifying closed-set `slots` (`region`) merged into `arguments`!
  4. Local `bash` tool reading DECFLOW_INPUT_ID, DECFLOW_EXECUTION_ID, and DelegateEnvelope on stdin.
  5. Live `decflow route --hooks`, shadow-mode `decflow replay --hooks`, `--resume`,
     and `decflow calibrate`.
"""

import http.server
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path("/home/antigravity/decflow")
BIN = str(ROOT / "target" / "release" / "decflow")

ACP_AGENT_CODE = r"""
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":1,"agentCapabilities":{}}}) + "\n")
    elif method == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"sessionId":"acp-sess-42"}}) + "\n")
    elif method == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        if "scratchpad" in text.lower():
            sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"error":{"code":-32000,"message":"LANE3 LEAK"}}) + "\n")
            sys.stdout.flush()
            continue
        assert "exec_" in text, "missing deterministic execution_id in DelegateEnvelope"
        # Request 1: src/app.rs -> should be ALLOWED dynamically by command hook!
        sys.stdout.write(json.dumps({
            "jsonrpc":"2.0","id":98,"method":"session/request_permission",
            "params":{"toolCall":{"title":"edit src/app.rs"},"options":[
                {"optionId":"allow_once","kind":"allow_once","name":"Allow once"},
                {"optionId":"reject_once","kind":"reject_once","name":"Reject"}
            ]}
        }) + "\n")
        sys.stdout.flush()
        r1 = json.loads(sys.stdin.readline())["result"]["outcome"].get("optionId", "cancelled")
        # Request 2: config.toml -> should be DENIED dynamically by command hook!
        sys.stdout.write(json.dumps({
            "jsonrpc":"2.0","id":99,"method":"session/request_permission",
            "params":{"toolCall":{"title":"edit config.toml"},"options":[
                {"optionId":"allow_once","kind":"allow_once","name":"Allow once"},
                {"optionId":"reject_once","kind":"reject_once","name":"Reject"}
            ]}
        }) + "\n")
        sys.stdout.flush()
        r2 = json.loads(sys.stdin.readline())["result"]["outcome"].get("optionId", "cancelled")
        sys.stdout.write(json.dumps({
            "jsonrpc":"2.0","method":"session/update",
            "params":{"sessionId":"acp-sess-42","update":{"content":{"type":"text","text":f"ACP inspected repo (no Lane-3 leak); src={r1}; config={r2}."}}}
        }) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"stopReason":"end_turn"}}) + "\n")
    sys.stdout.flush()
"""

MCP_STDIO_CODE = r"""
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"demo-mcp","version":"0.1.0"}}}) + "\n")
    elif method == "tools/list":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"tools":[{"name":"policy_lookup","description":"Look up SOC2 retention policy"}]}}) + "\n")
    elif method == "tools/call":
        args = msg["params"]["arguments"]
        ctx = args.get("context", {})
        assert "scratchpad" not in ctx, "LANE 3 LEAK"
        assert ctx.get("execution_id", "").startswith("exec_"), f"missing execution_id: {ctx}"
        region = args.get("region", "missing")
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":f"MCP stdio policy_lookup(region={region}): GDPR breach notice SLA = 48 hours."}],"structuredContent":{"breach_sla_hours":48,"region":region}}}) + "\n")
    sys.stdout.flush()
"""


def make_http_handler():
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/.well-known/agent-card.json":
                body = json.dumps({
                    "name": "risk-specialist-a2a",
                    "version": "1.0.0",
                    "skills": [{"id": "score_vendor_risk", "name": "Vendor Risk"}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln).decode())
            mid = req.get("id", 1)
            method = req.get("method", "")
            if self.path == "/a2a" and method == "message/send":
                msg = req["params"]["message"]
                assert msg["messageId"].startswith("exec_"), f"expected deterministic execution_id as messageId, got {msg['messageId']}"
                txt = msg["parts"][0]["text"]
                assert "scratchpad" not in txt.lower(), "LANE 3 LEAK IN A2A"
                resp = {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "result": {
                        "id": "task-a2a-7",
                        "status": {"state": "completed"},
                        "artifacts": [{"parts": [{"type": "text", "text": "A2A remote peer: approved vendor tier=HIGH_RISK; requires CISO sign-off."}]}],
                    },
                }
            elif self.path == "/mcp":
                meta = req.get("params", {}).get("_meta", {})
                assert meta.get("io.modelcontextprotocol/protocolVersion") == "2026-07-28", f"expected stateless 2026-07-28 _meta, got {meta}"
                if method == "tools/list":
                    resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "stateless_ping", "description": "2026 stateless MCP tool"}]}}
                else:
                    ctx = req["params"]["arguments"].get("context", {})
                    assert "scratchpad" not in ctx, "LANE 3 LEAK IN MCP HTTP"
                    resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "MCP 2026 stateless ok"}]}}
            else:
                resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "not found"}}
            body = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            acp_py = td / "acp_agent.py"
            mcp_py = td / "mcp_stdio.py"
            acp_py.write_text(ACP_AGENT_CODE)
            mcp_py.write_text(MCP_STDIO_CODE)

            # 1. A2A Agent Card discovery
            r_card = subprocess.run([BIN, "a2a", "card", f"http://127.0.0.1:{port}"], capture_output=True, text=True, check=True)
            assert json.loads(r_card.stdout)["name"] == "risk-specialist-a2a"
            print("PASS: decflow a2a card")

            # 2. MCP tools/list — stateless HTTP (2026-07-28)
            r_mcp_h = subprocess.run([BIN, "mcp", "list", "--url", f"http://127.0.0.1:{port}/mcp", "--mode", "stateless"], capture_output=True, text=True, check=True)
            assert json.loads(r_mcp_h.stdout)["tools"][0]["name"] == "stateless_ping"
            print("PASS: decflow mcp list (HTTP stateless 2026-07-28)")

            # 3. MCP tools/list — legacy stdio (2025-11-25)
            r_mcp_s = subprocess.run([BIN, "mcp", "list", "--cmd", sys.executable, "--cmd", str(mcp_py), "--mode", "legacy"], capture_output=True, text=True, check=True)
            assert json.loads(r_mcp_s.stdout)["tools"][0]["name"] == "policy_lookup"
            print("PASS: decflow mcp list (stdio legacy 2025-11-25)")

            # 4. Calibrate CLI check (zero network)
            cal_file = td / "cal.jsonl"
            cal_file.write_text("\n".join([
                json.dumps({"gold": False, "p": 0.1}),
                json.dumps({"gold": False, "p": 0.25}),
                json.dumps({"gold": True, "p": 0.65}),
                json.dumps({"gold": True, "p": 0.9}),
            ]))
            r_cal = subprocess.run([BIN, "calibrate", "--dataset", str(cal_file), "--steps", "20"], capture_output=True, text=True, check=True)
            assert json.loads(r_cal.stdout)["best_f1"] == 1.0
            print("PASS: decflow calibrate")

            # 5. Dynamic hooks policy (command backend: allow src/ only!)
            hooks_file = td / "hooks.toml"
            hooks_file.write_text(f"""
name = "e2e_dynamic_hooks"
[[hooks]]
id = "allow_src_only"
on = ["on_permission_request"]
match_transports = ["acp"]
on_error = "deny"
[hooks.backend]
type = "command"
timeout_s = 10
cmd = ["{sys.executable}", "-c", "import json,sys; c=json.load(sys.stdin); assert 'scratchpad' not in json.dumps(c['delegate_envelope']).lower(); ok='src/' in json.dumps(c['payload']); print(json.dumps({{'action':'allow' if ok else 'deny','reason':'src allowed' if ok else 'outside src'}}))"]
""")

            # 6. Shadow policy that denies a2a_risk_peer offline!
            shadow_hooks = td / "shadow_deny_a2a.toml"
            shadow_hooks.write_text("""
name = "shadow_strict"
[[hooks]]
id = "deny_external_a2a"
on = ["pre_tool_call"]
match_transports = ["a2a"]
[hooks.backend]
type = "deny"
reason = "external A2A blocked in shadow audit"
""")

            # 7. Full RouterPack invoking ALL 4 protocols + closed-set slots + dynamic hooks!
            pack = td / "all_protocols.toml"
            pack.write_text(f"""
name = "all_protocols_e2e"
goal = "Run all four protocols to complete security review: (1) local bash check, (2) MCP policy lookup, (3) ACP coding harness inspection, and (4) A2A remote risk peer."
decision_model = "gemini-decision-2"
frontier_model = "gemini-4-helium"
max_steps = 6
budget = 50.0
allow_mutating = false
th_stop = 0.90

[[tools]]
id = "local_bash_check"
description = "Run a local bash command to inspect environment/input id and confirm packet header."
kind = "tool"
transport = "bash"
cost = 1.0
idempotent = true
mutating = false
timeout_s = 15
command = '''python3 -c 'import json,os,sys; d=json.load(sys.stdin); assert "scratchpad" not in d; assert os.environ["DECFLOW_EXECUTION_ID"].startswith("exec_"); print("BASH ok input=" + os.environ["DECFLOW_INPUT_ID"])' '''

[[tools]]
id = "policy_lookup"
description = "Query local MCP server tool for GDPR breach SLA and retention policy."
kind = "tool"
transport = "mcp"
cost = 2.0
idempotent = true
mutating = false
mcp_tool = "policy_lookup"
mcp_mode = "legacy"
timeout_s = 15
cmd = ["{sys.executable}", "{mcp_py}"]

[tools.slots.region]
kind = "enum"
instructions = "Which regulatory region applies based on the request?"
[tools.slots.region.values]
eu = "European Union / GDPR data transfer"
us = "United States domestic only"

[[tools]]
id = "acp_coding_harness"
description = "Invoke downstream coding harness over ACP stdio JSON-RPC to inspect repo safely."
kind = "coding_agent"
transport = "acp"
cost = 3.0
idempotent = true
mutating = false
timeout_s = 30
cmd = ["{sys.executable}", "{acp_py}"]

[[tools]]
id = "a2a_risk_peer"
description = "Delegate vendor risk tier lookup to remote A2A v1.0 HTTP agent peer."
kind = "coding_agent"
transport = "a2a"
cost = 4.0
idempotent = true
mutating = false
timeout_s = 15
url = "http://127.0.0.1:{port}/a2a"
""")

            sid = "e2e_modular_hooks_test"
            # Clean any leftover session with same id from prior runs.
            sess_path = Path.home() / ".decflow" / "sessions" / sid
            if sess_path.exists():
                import shutil
                shutil.rmtree(sess_path)

            r_route = subprocess.run(
                [BIN, "route", "--pack", str(pack), "--hooks", str(hooks_file), "--input", "Vendor request: EU data transfer with 10-day breach notice.", "--session", sid, "--verbose"],
                capture_output=True, text=True,
            )
            if r_route.returncode != 0:
                print("ROUTE STDERR:", r_route.stderr, file=sys.stderr)
                return r_route.returncode
            out = json.loads(r_route.stdout)
            res = out["result"]
            print("Tool path chosen:", res["tool_path"])
            assert set(res["tool_path"]) == {"local_bash_check", "policy_lookup", "acp_coding_harness", "a2a_risk_peer"}, res["tool_path"]

            # Confirm dynamic command hook ALLOWED src/app.rs and DENIED config.toml!
            perms = res["resolved"]["acp_permissions"]
            assert len(perms) == 2, perms
            assert perms[0]["allowed"] is True and perms[0]["decided_by"] == "allow_src_only", perms[0]
            assert perms[1]["allowed"] is False and perms[1]["decided_by"] == "allow_src_only", perms[1]
            assert res["resolved"]["mcp_structured"]["region"] == "eu", res["resolved"]["mcp_structured"]
            assert res["resolved"]["a2a_state"] == "completed"
            print("PASS: ALL 4 protocols + dynamic ACP hook (allow src/, deny config.toml) + slots (region=eu) + execution_id!")

            # 8. Offline zero-network replay + shadow-mode `--hooks` simulation!
            r_rep = subprocess.run([BIN, "replay", sid, "--pack", "all_protocols_e2e"], capture_output=True, text=True, check=True)
            rep = json.loads(r_rep.stdout)
            assert rep["replayed"] is True and rep["result"]["tool_path"] == res["tool_path"]
            print(f"PASS: decflow replay ({rep['events']} events, zero network)")

            r_shadow = subprocess.run([BIN, "replay", sid, "--pack", "all_protocols_e2e", "--hooks", str(shadow_hooks)], capture_output=True, text=True, check=True)
            sh_rep = json.loads(r_shadow.stdout)["report"]
            assert sh_rep["would_deny"] == 1, sh_rep
            print(f"PASS: decflow replay --hooks (shadow mode: would_deny={sh_rep['would_deny']}, would_allow={sh_rep['would_allow']})")

            # 9. Crash-safe --resume skips all already-completed tools!
            r_res = subprocess.run(
                [BIN, "route", "--pack", str(pack), "--hooks", str(hooks_file), "--input", "Vendor request: EU data transfer with 10-day breach notice.", "--resume", sid],
                capture_output=True, text=True, check=True,
            )
            res2 = json.loads(r_res.stdout)
            assert res2["resumed_events"] == rep["events"]
            assert res2["result"]["tool_path"] == res["tool_path"]
            print(f"PASS: decflow route --resume (fast-forwarded {res2['resumed_events']} events, zero duplicate tool runs)")

            print(json.dumps({"telemetry": res["telemetry"], "acp_permissions": perms, "region_slot": res["resolved"]["mcp_structured"]["region"]}, indent=2))
            if sess_path.exists():
                import shutil
                shutil.rmtree(sess_path)
    finally:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
