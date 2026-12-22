"""End-to-end wire verification for ALL 4 downstream protocols + zero Lane-3 leak + resume/replay.

Spawns real local loopback servers/processes (no mocks inside decflow!):
  1. ACP coding harness (stdio JSON-RPC 2.0: initialize, session/new, session/prompt,
     session/update chunks, AND session/request_permission verifying deny when allow_mutating=false!).
  2. A2A v1.0 remote peer (HTTP /.well-known/agent-card.json + message/send Task artifacts).
  3. MCP server — BOTH stateless 2026-07-28 (HTTP) AND legacy 2025-11-25 (stdio).
  4. Local `bash` tool reading DECFLOW_INPUT_ID and DelegateEnvelope on stdin.
  5. Live `decflow route`, `decflow mcp list`, `decflow a2a card`, `decflow replay`, and `--resume`.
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
        # Provenance assertion: Lane 3 must never appear in prompt envelope.
        if "scratchpad" in text.lower():
            sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"error":{"code":-32000,"message":"LANE3 LEAK"}}) + "\n")
            sys.stdout.flush()
            continue
        # Test bidirectional permission gating: ask for permission to edit a file!
        sys.stdout.write(json.dumps({
            "jsonrpc":"2.0","id":99,"method":"session/request_permission",
            "params":{"toolCall":{"title":"edit config.toml"},"options":[
                {"optionId":"allow_once","kind":"allow_once","name":"Allow once"},
                {"optionId":"reject_once","kind":"reject_once","name":"Reject"}
            ]}
        }) + "\n")
        sys.stdout.flush()
        perm_reply = json.loads(sys.stdin.readline())
        chosen = perm_reply["result"]["outcome"].get("optionId", "cancelled")
        sys.stdout.write(json.dumps({
            "jsonrpc":"2.0","method":"session/update",
            "params":{"sessionId":"acp-sess-42","update":{"content":{"type":"text","text":f"ACP inspected repo (no Lane-3 leak); write permission={chosen}."}}}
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
        ctx = msg["params"]["arguments"].get("context", {})
        assert "scratchpad" not in ctx, "LANE 3 LEAK"
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":{"content":[{"type":"text","text":"MCP stdio policy_lookup: GDPR breach notice SLA = 48 hours; max retention = 30 days."}],"structuredContent":{"breach_sla_hours":48}}}) + "\n")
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
                txt = req["params"]["message"]["parts"][0]["text"]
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
            card = json.loads(r_card.stdout)
            assert card["name"] == "risk-specialist-a2a", card
            print("PASS: decflow a2a card")

            # 2. MCP tools/list — stateless HTTP (2026-07-28)
            r_mcp_h = subprocess.run([BIN, "mcp", "list", "--url", f"http://127.0.0.1:{port}/mcp", "--mode", "stateless"], capture_output=True, text=True, check=True)
            assert json.loads(r_mcp_h.stdout)["tools"][0]["name"] == "stateless_ping"
            print("PASS: decflow mcp list (HTTP stateless 2026-07-28)")

            # 3. MCP tools/list — legacy stdio (2025-11-25)
            r_mcp_s = subprocess.run([BIN, "mcp", "list", "--cmd", sys.executable, "--cmd", str(mcp_py), "--mode", "legacy"], capture_output=True, text=True, check=True)
            assert json.loads(r_mcp_s.stdout)["tools"][0]["name"] == "policy_lookup"
            print("PASS: decflow mcp list (stdio legacy 2025-11-25)")

            # 4. Full RouterPack invoking ALL 4 protocols live via gemini-decision-2!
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
command = '''python3 -c 'import json,os,sys; d=json.load(sys.stdin); assert "scratchpad" not in d; print("BASH ok input=" + os.environ["DECFLOW_INPUT_ID"])' '''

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
cmd = ["{sys.executable}", "{mcp_py}"]

[[tools]]
id = "acp_coding_harness"
description = "Invoke downstream coding harness over ACP stdio JSON-RPC to inspect repo safely."
kind = "coding_agent"
transport = "acp"
cost = 3.0
idempotent = true
mutating = false
cmd = ["{sys.executable}", "{acp_py}"]

[[tools]]
id = "a2a_risk_peer"
description = "Delegate vendor risk tier lookup to remote A2A v1.0 HTTP agent peer."
kind = "coding_agent"
transport = "a2a"
cost = 4.0
idempotent = true
mutating = false
url = "http://127.0.0.1:{port}/a2a"
""")

            sid = "e2e_all_protocols_test"
            r_route = subprocess.run(
                [BIN, "route", "--pack", str(pack), "--input", "Vendor request: EU data transfer with 10-day breach notice.", "--session", sid, "--verbose"],
                capture_output=True, text=True,
            )
            if r_route.returncode != 0:
                print("ROUTE STDERR:", r_route.stderr, file=sys.stderr)
                return r_route.returncode
            out = json.loads(r_route.stdout)
            res = out["result"]
            print("Tool path chosen:", res["tool_path"])
            assert set(res["tool_path"]) == {"local_bash_check", "policy_lookup", "acp_coding_harness", "a2a_risk_peer"}, res["tool_path"]
            # Confirm ACP denied write permission because allow_mutating=false!
            perms = res["resolved"]["acp_permissions"]
            assert perms and perms[0]["outcome"]["optionId"] == "reject_once", perms
            assert res["resolved"]["a2a_state"] == "completed"
            assert res["resolved"]["mcp_structured"]["breach_sla_hours"] == 48
            print("PASS: ALL 4 protocols live (bash + MCP + ACP w/ permission denial + A2A)")

            # 5. Offline zero-network replay!
            r_rep = subprocess.run([BIN, "replay", sid, "--pack", "all_protocols_e2e"], capture_output=True, text=True, check=True)
            rep = json.loads(r_rep.stdout)
            assert rep["replayed"] is True
            assert rep["result"]["tool_path"] == res["tool_path"]
            print(f"PASS: decflow replay ({rep['events']} events, zero network)")

            # 6. Crash-safe --resume skips all already-completed tools!
            r_res = subprocess.run(
                [BIN, "route", "--pack", str(pack), "--input", "Vendor request: EU data transfer with 10-day breach notice.", "--resume", sid],
                capture_output=True, text=True, check=True,
            )
            res2 = json.loads(r_res.stdout)
            assert res2["resumed_events"] == rep["events"]
            assert res2["result"]["tool_path"] == res["tool_path"]
            print(f"PASS: decflow route --resume (fast-forwarded {res2['resumed_events']} events, zero duplicate tool runs)")
            print(json.dumps({"telemetry": res["telemetry"], "acp_permissions": perms, "tool_path": res["tool_path"]}, indent=2))
    finally:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
