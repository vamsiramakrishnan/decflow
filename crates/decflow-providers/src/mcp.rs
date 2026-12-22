use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

const MCP_VERSION_STATELESS: &str = "2026-07-28";
const MCP_VERSION_LEGACY: &str = "2025-11-25";

/// Discover tools from an MCP server over stdio (`cmd`) or HTTP (`url`).
/// Supports both `2026-07-28` stateless (`_meta`, optional `server/discover`)
/// and `2025-11-25` legacy (`initialize` -> `notifications/initialized`).
pub fn list_mcp_tools(
    cmd: &[String],
    url: Option<&str>,
    mode: &str,
    auth_env: Option<&str>,
) -> Result<Value, ProviderError> {
    if let Some(u) = url {
        mcp_http_rpc(u, "tools/list", json!({}), mode, auth_env)
    } else {
        mcp_stdio_rpc(cmd, None, "tools/list", json!({}), mode)
    }
}

/// Invoke an MCP tool via `tools/call` over stdio or HTTP.
/// Passes strictly Lane-1/Lane-2 `DelegateEnvelope` inside `arguments.context` (zero Lane 3!).
pub fn run_mcp_tool(tool: &ToolSpec, envelope: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
    let tool_name = tool.mcp_tool.as_deref().unwrap_or(&tool.id);
    let mode = tool.mcp_mode.as_deref().unwrap_or("auto");

    let mut args = match &tool.mcp_args {
        Some(Value::Object(map)) => map.clone(),
        _ => serde_json::Map::new(),
    };
    args.insert(
        "context".to_string(),
        serde_json::to_value(envelope).unwrap_or(Value::Null),
    );
    let params = json!({
        "name": tool_name,
        "arguments": Value::Object(args),
    });

    let res = if let Some(url) = &tool.url {
        mcp_http_rpc(url, "tools/call", params, mode, tool.auth_env.as_deref())?
    } else if !tool.cmd.is_empty() {
        mcp_stdio_rpc(&tool.cmd, tool.cwd.as_deref(), "tools/call", params, mode)?
    } else {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            "MCP transport requires either `url` (HTTP) or `cmd` (stdio)".into(),
        ));
    };

    let is_err = res.get("isError").and_then(|v| v.as_bool()).unwrap_or(false);
    let mut texts = Vec::new();
    if let Some(content) = res.get("content").and_then(|v| v.as_array()) {
        for item in content {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                texts.push(t.to_string());
            } else {
                texts.push(serde_json::to_string(item).unwrap_or_default());
            }
        }
    }
    let evidence = if texts.is_empty() {
        Some(serde_json::to_string(&res).unwrap_or_default())
    } else {
        Some(texts.join("\n"))
    };
    if is_err {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            evidence.unwrap_or_else(|| "MCP tool returned isError=true".into()),
        ));
    }
    let mut resolved = BTreeMap::new();
    resolved.insert("mcp_tool".into(), Value::String(tool_name.to_string()));
    if let Some(sc) = res.get("structuredContent") {
        resolved.insert("mcp_structured".into(), sc.clone());
    }
    Ok(ToolOutput { evidence, resolved })
}

fn attach_stateless_meta(params: &mut Value) {
    if let Some(obj) = params.as_object_mut() {
        obj.entry("_meta".to_string()).or_insert_with(|| {
            json!({
                "io.modelcontextprotocol/protocolVersion": MCP_VERSION_STATELESS,
                "io.modelcontextprotocol/capabilities": {}
            })
        });
    }
}

fn mcp_http_rpc(
    url: &str,
    method: &str,
    params: Value,
    mode: &str,
    auth_env: Option<&str>,
) -> Result<Value, ProviderError> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(60))
        .build();

    let post = |payload: Value, session_id: Option<&str>| -> Result<(Value, Option<String>), ProviderError> {
        let mut req = agent
            .post(url)
            .set("Content-Type", "application/json")
            .set("Accept", "application/json");
        if let Some(var) = auth_env {
            let tok = env::var(var).map_err(|_| ProviderError::Auth(format!("env var '{var}' not set")))?;
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        if let Some(sid) = session_id {
            req = req.set("Mcp-Session-Id", sid);
        }
        match req.send_json(payload) {
            Ok(r) => {
                let sid = r.header("Mcp-Session-Id").map(|s| s.to_string());
                let body = r
                    .into_json::<Value>()
                    .map_err(|e| ProviderError::Protocol(format!("invalid MCP HTTP JSON: {e}")))?;
                Ok((body, sid))
            }
            Err(ureq::Error::Status(code, r)) => Err(ProviderError::Transport(format!(
                "MCP HTTP {code} from {url}: {}",
                r.into_string().unwrap_or_default()
            ))),
            Err(ureq::Error::Transport(t)) => {
                Err(ProviderError::Transport(format!("MCP HTTP {url} failed: {t}")))
            }
        }
    };

    let try_stateless = |mut p: Value| -> Result<Value, ProviderError> {
        attach_stateless_meta(&mut p);
        let (resp, _) = post(json!({"jsonrpc":"2.0","id":1,"method":method,"params":p}), None)?;
        if let Some(err) = resp.get("error") {
            return Err(ProviderError::Protocol(format!("MCP error: {err}")));
        }
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    };

    let try_legacy = |p: Value| -> Result<Value, ProviderError> {
        let (init_resp, sid) = post(
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_VERSION_LEGACY,
                    "capabilities": {},
                    "clientInfo": { "name": "decflow", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            None,
        )?;
        if let Some(err) = init_resp.get("error") {
            return Err(ProviderError::Protocol(format!("MCP init error: {err}")));
        }
        let _ = post(
            json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
            sid.as_deref(),
        );
        let (resp, _) = post(json!({"jsonrpc":"2.0","id":2,"method":method,"params":p}), sid.as_deref())?;
        if let Some(err) = resp.get("error") {
            return Err(ProviderError::Protocol(format!("MCP error: {err}")));
        }
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    };

    match mode {
        "stateless" => try_stateless(params),
        "legacy" => try_legacy(params),
        _ => try_stateless(params.clone()).or_else(|_| try_legacy(params)),
    }
}

fn mcp_stdio_rpc(
    cmd_args: &[String],
    cwd: Option<&str>,
    method: &str,
    mut params: Value,
    mode: &str,
) -> Result<Value, ProviderError> {
    if cmd_args.is_empty() {
        return Err(ProviderError::Tool("mcp".into(), "empty stdio cmd".into()));
    }
    let mut cmd = Command::new(&cmd_args[0]);
    cmd.args(&cmd_args[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| ProviderError::Tool("mcp".into(), format!("spawn '{}' failed: {e}", cmd_args[0])))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| ProviderError::Tool("mcp".into(), "missing stdin".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ProviderError::Tool("mcp".into(), "missing stdout".into()))?;
    let mut reader = BufReader::new(stdout);

    let send = |w: &mut std::process::ChildStdin, msg: &Value| -> Result<(), ProviderError> {
        let s = serde_json::to_string(msg).map_err(|e| ProviderError::Protocol(e.to_string()))?;
        writeln!(w, "{s}")
            .and_then(|_| w.flush())
            .map_err(|e| ProviderError::Transport(format!("MCP stdio write failed: {e}")))
    };
    let read_id = |r: &mut BufReader<std::process::ChildStdout>, target: u64| -> Result<Value, ProviderError> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = r
                .read_line(&mut line)
                .map_err(|e| ProviderError::Transport(format!("MCP stdio read failed: {e}")))?;
            if n == 0 {
                return Err(ProviderError::Protocol(format!("MCP server closed stdout waiting for id={target}")));
            }
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(t)
                .map_err(|e| ProviderError::Protocol(format!("invalid MCP stdio JSON: {e}")))?;
            if v.get("id").and_then(|x| x.as_u64()) == Some(target) {
                if let Some(err) = v.get("error") {
                    return Err(ProviderError::Protocol(format!("MCP error: {err}")));
                }
                return Ok(v.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    };

    let result = if mode == "stateless" {
        attach_stateless_meta(&mut params);
        send(&mut stdin, &json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}))?;
        read_id(&mut reader, 1)
    } else {
        // Legacy / auto stdio: initialize handshake works with all stdio MCP servers cleanly.
        let init = send(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_VERSION_LEGACY,
                    "capabilities": {},
                    "clientInfo": { "name": "decflow", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
        )
        .and_then(|_| read_id(&mut reader, 1));
        if init.is_ok() {
            let _ = send(&mut stdin, &json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}));
            send(&mut stdin, &json!({"jsonrpc":"2.0","id":2,"method":method,"params":params}))?;
            read_id(&mut reader, 2)
        } else {
            init
        }
    };

    drop(stdin);
    let _ = child.wait();
    result
}
