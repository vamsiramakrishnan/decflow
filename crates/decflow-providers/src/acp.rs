use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

/// Bidirectional Agent Client Protocol (ACP) client over stdio JSON-RPC 2.0.
///
/// Drives ANY ACP-compliant coding harness (`fx acp`, `gemini --acp`, Claude Code,
/// Codex, custom agents) using:
///   `initialize` -> `session/new` -> `session/prompt`
///
/// Decision-harness safety advantage:
/// - Receives ONLY `DelegateEnvelope` (Lane 1 + Lane 2 — zero Lane-3 leak!).
/// - Handles `session/request_permission` callbacks directly against `allow_mutating`
///   (cancels/rejects mutating requests when `allow_mutating=false`, records every
///   permission decision in `resolved.acp_permissions`).
/// - Handles read-only `fs/read_text_file` callbacks cleanly inside the harness boundary.
pub fn run_acp_tool(
    tool: &ToolSpec,
    envelope: &DelegateEnvelope,
    allow_mutating: bool,
) -> Result<ToolOutput, ProviderError> {
    if tool.cmd.is_empty() {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            "ACP transport requires `cmd` (e.g. [\"fx\", \"acp\"])".into(),
        ));
    }

    let mut cmd = Command::new(&tool.cmd[0]);
    cmd.args(&tool.cmd[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(cwd) = &tool.cwd {
        cmd.current_dir(cwd);
    }

    let mut child = cmd.spawn().map_err(|e| {
        ProviderError::Tool(tool.id.clone(), format!("failed spawning ACP harness '{}': {e}", tool.cmd[0]))
    })?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| ProviderError::Tool(tool.id.clone(), "missing ACP stdin".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ProviderError::Tool(tool.id.clone(), "missing ACP stdout".into()))?;
    let mut reader = BufReader::new(stdout);

    let send_msg = |w: &mut std::process::ChildStdin, msg: &Value| -> Result<(), ProviderError> {
        let line = serde_json::to_string(msg)
            .map_err(|e| ProviderError::Tool(tool.id.clone(), format!("JSON encode error: {e}")))?;
        writeln!(w, "{line}")
            .and_then(|_| w.flush())
            .map_err(|e| ProviderError::Tool(tool.id.clone(), format!("ACP write error: {e}")))
    };

    let read_until_id = |r: &mut BufReader<std::process::ChildStdout>,
                         w: &mut std::process::ChildStdin,
                         target_id: u64,
                         updates: &mut Vec<String>,
                         perms: &mut Vec<Value>|
     -> Result<Value, ProviderError> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = r.read_line(&mut line).map_err(|e| {
                ProviderError::Tool(tool.id.clone(), format!("ACP read error: {e}"))
            })?;
            if n == 0 {
                return Err(ProviderError::Tool(
                    tool.id.clone(),
                    format!("ACP harness closed stdout while waiting for id={target_id}"),
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let msg: Value = serde_json::from_str(trimmed).map_err(|e| {
                ProviderError::Tool(tool.id.clone(), format!("invalid ACP JSON-RPC line: {e}"))
            })?;

            // Check if this is the response to our outstanding request.
            if msg.get("id").and_then(|v| v.as_u64()) == Some(target_id)
                && (msg.get("result").is_some() || msg.get("error").is_some())
            {
                if let Some(err) = msg.get("error") {
                    return Err(ProviderError::Tool(
                        tool.id.clone(),
                        format!("ACP error: {err}"),
                    ));
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }

            // Server -> Client notifications and permission/fs callbacks.
            let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
            let cb_id = msg.get("id").cloned();
            let params = msg.get("params").cloned().unwrap_or(Value::Null);

            if method == "session/update" {
                if let Some(txt) = extract_update_text(&params) {
                    updates.push(txt);
                }
            } else if method == "session/request_permission" {
                let outcome = decide_acp_permission(&params, allow_mutating);
                perms.push(json!({
                    "request": params.get("toolCall").cloned().unwrap_or(Value::Null),
                    "allowed": allow_mutating,
                    "outcome": outcome,
                }));
                if let Some(id_val) = cb_id {
                    send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "result": {"outcome": outcome}}))?;
                }
            } else if method == "fs/read_text_file" {
                if let Some(id_val) = cb_id {
                    let path_str = params.get("path").and_then(|p| p.as_str()).unwrap_or("");
                    match std::fs::read_to_string(path_str) {
                        Ok(content) => {
                            send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "result": {"content": content}}))?;
                        }
                        Err(e) => {
                            send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32000, "message": e.to_string()}}))?;
                        }
                    }
                }
            } else if method == "fs/write_text_file" {
                if let Some(id_val) = cb_id {
                    if !allow_mutating {
                        perms.push(json!({"method": "fs/write_text_file", "allowed": false}));
                        send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32001, "message": "blocked by decflow allow_mutating=false"}}))?;
                    } else {
                        let path_str = params.get("path").and_then(|p| p.as_str()).unwrap_or("");
                        let content = params.get("content").and_then(|c| c.as_str()).unwrap_or("");
                        match std::fs::write(path_str, content) {
                            Ok(()) => send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "result": {}}))?,
                            Err(e) => send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32000, "message": e.to_string()}}))?,
                        }
                    }
                }
            } else if let Some(id_val) = cb_id {
                send_msg(w, &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32601, "message": format!("unsupported client callback: {method}")}}))?;
            }
        }
    };

    let mut updates = Vec::new();
    let mut perms = Vec::new();

    // 1. initialize
    send_msg(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": true, "writeTextFile": allow_mutating }
                },
                "clientInfo": { "name": "decflow", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
    )?;
    let _init = read_until_id(&mut reader, &mut stdin, 1, &mut updates, &mut perms)?;

    // 2. session/new
    let cwd = tool
        .cwd
        .clone()
        .or_else(|| std::env::current_dir().ok().map(|p| p.display().to_string()))
        .unwrap_or_else(|| ".".into());
    send_msg(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": cwd, "mcpServers": [] }
        }),
    )?;
    let sess = read_until_id(&mut reader, &mut stdin, 2, &mut updates, &mut perms)?;
    let session_id = sess
        .get("sessionId")
        .and_then(|s| s.as_str())
        .unwrap_or("default")
        .to_string();

    // 3. session/prompt (strictly Lane 1 + Lane 2 DelegateEnvelope — ZERO Lane 3!)
    let env_json = serde_json::to_string(envelope).unwrap_or_default();
    let prompt_text = match &tool.prompt {
        Some(p) => format!("{p}\n\nDELEGATE CONTEXT (decflow.delegate.v1):\n{env_json}"),
        None => format!(
            "Analyze the provided grounded context (decflow.delegate.v1) and return concise findings:\n{env_json}"
        ),
    };
    send_msg(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": prompt_text }]
            }
        }),
    )?;
    let prompt_res = read_until_id(&mut reader, &mut stdin, 3, &mut updates, &mut perms)?;

    drop(stdin);
    let _ = child.wait();

    let stop_reason = prompt_res
        .get("stopReason")
        .and_then(|s| s.as_str())
        .unwrap_or("end_turn")
        .to_string();

    let mut resolved = BTreeMap::new();
    resolved.insert("acp_stop_reason".into(), Value::String(stop_reason));
    resolved.insert("acp_session_id".into(), Value::String(session_id));
    resolved.insert("acp_permissions".into(), Value::Array(perms));

    let evidence = if updates.is_empty() {
        prompt_res.get("text").and_then(|v| v.as_str()).map(|s| s.to_string())
    } else {
        Some(updates.join(""))
    };
    Ok(ToolOutput { evidence, resolved })
}

fn extract_update_text(params: &Value) -> Option<String> {
    let upd = params.get("update").unwrap_or(params);
    // Support both agent_message_chunk content object and content arrays.
    if let Some(txt) = upd.get("content").and_then(|c| c.get("text")).and_then(|t| t.as_str()) {
        return Some(txt.to_string());
    }
    if let Some(txt) = upd.get("text").and_then(|t| t.as_str()) {
        return Some(txt.to_string());
    }
    if let Some(arr) = upd.get("content").and_then(|c| c.as_array()) {
        let joined: String = arr
            .iter()
            .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
            .collect();
        if !joined.is_empty() {
            return Some(joined);
        }
    }
    None
}

fn decide_acp_permission(params: &Value, allow_mutating: bool) -> Value {
    let options = params.get("options").and_then(|v| v.as_array());
    if allow_mutating {
        if let Some(opts) = options {
            if let Some(id) = opts
                .iter()
                .find(|o| o.get("kind").and_then(|k| k.as_str()) == Some("allow_once"))
                .and_then(|o| o.get("optionId").and_then(|i| i.as_str()))
            {
                return json!({"outcome": "selected", "optionId": id});
            }
        }
        json!({"outcome": "selected", "optionId": "allow_once"})
    } else {
        if let Some(opts) = options {
            if let Some(id) = opts
                .iter()
                .find(|o| {
                    matches!(
                        o.get("kind").and_then(|k| k.as_str()),
                        Some("reject_once") | Some("reject_always")
                    )
                })
                .and_then(|o| o.get("optionId").and_then(|i| i.as_str()))
            {
                return json!({"outcome": "selected", "optionId": id});
            }
        }
        json!({"outcome": "cancelled"})
    }
}
