use crate::pool::{read_rpc_response, StdioMcpPool};
use crate::process::ManagedRpcChild;
use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::process::Command;
use std::time::{Duration, Instant};

const MCP_VERSION_STATELESS: &str = "2026-07-28";
const MCP_VERSION_LEGACY: &str = "2025-11-25";

/// Discover tools from an MCP server over stdio (`cmd`) or HTTP (`url`).
/// Supports both `2026-07-28` stateless (`_meta`) and `2025-11-25` legacy (`initialize`).
pub fn list_mcp_tools(
    cmd: &[String],
    url: Option<&str>,
    mode: &str,
    auth_env: Option<&str>,
) -> Result<Value, ProviderError> {
    let timeout = Duration::from_secs(60);
    if let Some(u) = url {
        mcp_http_rpc(u, "tools/list", json!({}), mode, auth_env, timeout)
    } else {
        mcp_stdio_rpc(cmd, None, "tools/list", json!({}), mode, timeout)
    }
}

/// Invoke an MCP tool via `tools/call` over stdio (with optional warm `StdioMcpPool`) or HTTP.
/// Merges static `mcp_args`, closed-set `envelope.args` slots, and Lane-1/Lane-2 `context`.
pub fn run_mcp_tool(tool: &ToolSpec, envelope: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
    run_mcp_tool_pooled(tool, envelope, None)
}

pub fn run_mcp_tool_pooled(
    tool: &ToolSpec,
    envelope: &DelegateEnvelope,
    pool: Option<&StdioMcpPool>,
) -> Result<ToolOutput, ProviderError> {
    let tool_name = tool.mcp_tool.as_deref().unwrap_or(&tool.id);
    let mode = tool.mcp_mode.as_deref().unwrap_or("auto");
    let timeout = Duration::from_secs(tool.timeout_s.unwrap_or(60));

    let mut args = match &tool.mcp_args {
        Some(Value::Object(map)) => map.clone(),
        _ => serde_json::Map::new(),
    };
    // Overlay closed-set typed argument slots extracted by `ToolRouter`.
    for (k, v) in &envelope.args {
        args.insert(k.clone(), v.clone());
    }
    args.insert(
        "context".to_string(),
        serde_json::to_value(envelope).unwrap_or(Value::Null),
    );
    let params = json!({
        "name": tool_name,
        "arguments": Value::Object(args),
    });

    let res = if let Some(url) = &tool.url {
        mcp_http_rpc(url, "tools/call", params, mode, tool.auth_env.as_deref(), timeout)?
    } else if !tool.cmd.is_empty() {
        if let (Some(p), true) = (pool, mode != "stateless") {
            p.call(&tool.cmd, tool.cwd.as_deref(), "tools/call", params, timeout)?
        } else {
            mcp_stdio_rpc(&tool.cmd, tool.cwd.as_deref(), "tools/call", params, mode, timeout)?
        }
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
    Ok(ToolOutput { evidence, images: Vec::new(), resolved })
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
    timeout: Duration,
) -> Result<Value, ProviderError> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(timeout)
        .timeout_write(Duration::from_secs(30))
        .build();

    let post = |payload: Value, session_id: Option<&str>| -> Result<(Value, Option<String>), ProviderError> {
        let mut req = agent
            .post(url)
            .set("Content-Type", "application/json")
            .set("Accept", "application/json, text/event-stream");
        if let Some(var) = auth_env {
            let tok = env::var(var).map_err(|_| ProviderError::Auth(format!("env var '{var}' not set")))?;
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
        if let Some(sid) = session_id {
            req = req.set("Mcp-Session-Id", sid);
        }
        match req.send_json(payload) {
            Ok(r) => {
                let status = r.status();
                let sid = r.header("Mcp-Session-Id").map(|s| s.to_string());
                let ctype = r
                    .header("Content-Type")
                    .unwrap_or("application/json")
                    .to_ascii_lowercase();
                if status == 202 || status == 204 {
                    return Ok((Value::Null, sid));
                }
                let text = r
                    .into_string()
                    .map_err(|e| ProviderError::Protocol(format!("reading MCP HTTP body failed: {e}")))?;
                let body = parse_mcp_http_body(&ctype, &text)?;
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
    timeout: Duration,
) -> Result<Value, ProviderError> {
    if cmd_args.is_empty() {
        return Err(ProviderError::Tool("mcp".into(), "empty stdio cmd".into()));
    }
    let mut cmd = Command::new(&cmd_args[0]);
    cmd.args(&cmd_args[1..]);
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    let mut child = ManagedRpcChild::spawn(cmd, "mcp")?;
    let deadline = Instant::now() + timeout;

    let result = if mode == "stateless" {
        attach_stateless_meta(&mut params);
        child.send_json(
            &json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}),
            "mcp",
        )?;
        read_rpc_response(&child, 1, deadline, "mcp")
    } else {
        let init = child
            .send_json(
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
                "mcp",
            )
            .and_then(|_| read_rpc_response(&child, 1, deadline, "mcp"));
        if init.is_ok() {
            let _ = child.send_json(
                &json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
                "mcp",
            );
            child.send_json(
                &json!({"jsonrpc":"2.0","id":2,"method":method,"params":params}),
                "mcp",
            )?;
            read_rpc_response(&child, 2, deadline, "mcp")
        } else {
            init
        }
    };

    child.shutdown();
    result
}

/// Parse MCP Streamable HTTP response bodies: plain `application/json` OR `text/event-stream` SSE.
pub(crate) fn parse_mcp_http_body(content_type: &str, text: &str) -> Result<Value, ProviderError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Value::Null);
    }
    if content_type.contains("text/event-stream") || trimmed.starts_with("event:") || trimmed.starts_with("data:") {
        let mut last_msg: Option<Value> = None;
        for line in trimmed.lines() {
            if let Some(payload) = line.trim().strip_prefix("data:") {
                let data = payload.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if v.get("result").is_some() || v.get("error").is_some() {
                        last_msg = Some(v);
                    }
                }
            }
        }
        return last_msg.ok_or_else(|| {
            ProviderError::Protocol(format!("no JSON-RPC result/error found in MCP SSE stream: {trimmed}"))
        });
    }
    serde_json::from_str::<Value>(trimmed)
        .map_err(|e| ProviderError::Protocol(format!("invalid MCP HTTP JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mcp_streamable_http_sse_and_json() {
        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progress\":1}}\n\nevent: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"tools\":[{\"name\":\"adk_search\"}]}}\n";
        let v = parse_mcp_http_body("text/event-stream", sse).unwrap();
        assert_eq!(v["result"]["tools"][0]["name"], "adk_search");

        let plain = r#"{"jsonrpc":"2.0","id":1,"result":{"ok":true}}"#;
        assert_eq!(parse_mcp_http_body("application/json", plain).unwrap()["result"]["ok"], true);
    }
}

