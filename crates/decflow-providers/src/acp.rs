use crate::process::{command, ManagedRpcChild};
use decflow_core::{
    DelegateEnvelope, ExecutionContext, HookAction, HookContext, HookEventKind,
    ProviderError, ToolOutput, ToolSpec, ToolTransport,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// Bidirectional Agent Client Protocol (ACP) client over stdio JSON-RPC 2.0.
///
/// Design principles:
/// - Transport stays policy-agnostic: no hardcoded security/injection heuristics inside ACP.
/// - Permissions (`session/request_permission` and `fs/write_text_file`) are dynamically
///   evaluated by the caller's `HookChain` (`HookEventKind::OnPermissionRequest`), supporting
///   command scripts, HTTP webhooks, host RPC callbacks (`decflow serve`), or user-authored
///   decision packs. Falls back to `allow_mutating` when no hook matches or all hooks defer.
/// - Strictly forwards `DelegateEnvelope` (Lane 1 + Lane 2 only, no Lane 3).
/// - Uses `ManagedRpcChild` for bounded concurrent stderr draining and enforced `timeout_s`,
///   sending ACP `session/cancel` before killing a timed-out harness.
pub fn run_acp_tool(
    tool: &ToolSpec,
    envelope: &DelegateEnvelope,
    ctx: &ExecutionContext<'_>,
) -> Result<ToolOutput, ProviderError> {
    if tool.cmd.is_empty() {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            "ACP transport requires `cmd` (e.g. [\"fx\", \"acp\"])".into(),
        ));
    }

    let timeout = Duration::from_secs(tool.timeout_s.unwrap_or(120));
    let deadline = Instant::now() + timeout;
    let mut acp = Acp {
        child: ManagedRpcChild::spawn(command(&tool.cmd, tool.cwd.as_deref()), &tool.id)?,
        deadline,
        tool,
        envelope,
        ctx,
        updates: Vec::new(),
        perms: Vec::new(),
    };
    let has_perm_hook = ctx.hooks.has_matching(
        HookEventKind::OnPermissionRequest,
        Some(&tool.id),
        Some(&ToolTransport::Acp),
        true,
    );
    let advertise_write = ctx.allow_mutating || has_perm_hook;

    let agent = acp.call(
        1,
        "initialize",
        json!({
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": { "readTextFile": true, "writeTextFile": advertise_write }
            },
            "clientInfo": { "name": "decflow", "version": env!("CARGO_PKG_VERSION") }
        }),
    )?;

    let cwd = tool
        .cwd
        .clone()
        .or_else(|| std::env::current_dir().ok().map(|p| p.display().to_string()))
        .unwrap_or_else(|| ".".into());
    let session = json!({ "cwd": cwd, "mcpServers": [] });
    let sess = acp.call(2, "session/new", session.clone()).or_else(|refused| {
        // Not signed in. A key from the environment is the only way that needs no person.
        let methods = agent["authMethods"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str());
        let Some(method) = methods.into_iter().find(|id| id.contains("api-key")) else { return Err(refused) };
        acp.call(4, "authenticate", json!({ "methodId": method }))?;
        acp.call(5, "session/new", session)
    })?;
    let session_id = sess
        .get("sessionId")
        .and_then(|s| s.as_str())
        .unwrap_or("default")
        .to_string();

    let env_json = serde_json::to_string(envelope).unwrap_or_default();
    let prompt_text = match &tool.prompt {
        Some(p) => format!("{p}\n\nDELEGATE CONTEXT (decflow.delegate.v1):\n{env_json}"),
        None => format!(
            "Analyze the provided grounded context (decflow.delegate.v1) and return concise findings:\n{env_json}"
        ),
    };
    let prompt = json!({ "sessionId": session_id, "prompt": [{ "type": "text", "text": prompt_text }] });
    let prompt_res = match acp.call(3, "session/prompt", prompt) {
        Ok(r) => r,
        Err(err) => {
            let _ = acp.child.send_json(
                &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": session_id}}),
                &tool.id,
            );
            acp.child.kill();
            return Err(err);
        }
    };

    acp.child.shutdown();

    let stop_reason = prompt_res
        .get("stopReason")
        .and_then(|s| s.as_str())
        .unwrap_or("end_turn")
        .to_string();

    let mut resolved = BTreeMap::new();
    resolved.insert("acp_stop_reason".into(), Value::String(stop_reason));
    resolved.insert("acp_session_id".into(), Value::String(session_id));
    resolved.insert("acp_permissions".into(), Value::Array(acp.perms));

    let evidence = if acp.updates.is_empty() {
        prompt_res.get("text").and_then(|v| v.as_str()).map(|s| s.to_string())
    } else {
        Some(acp.updates.join(""))
    };
    Ok(ToolOutput { evidence, images: Vec::new(), resolved })
}

/// One running harness, and what it has said and asked for so far.
struct Acp<'a> {
    child: ManagedRpcChild,
    deadline: Instant,
    tool: &'a ToolSpec,
    envelope: &'a DelegateEnvelope,
    ctx: &'a ExecutionContext<'a>,
    updates: Vec<String>,
    perms: Vec<Value>,
}

impl Acp<'_> {
    /// Send a request and wait for its result, answering the harness's own requests meanwhile.
    fn call(&mut self, id: u64, method: &str, params: Value) -> Result<Value, ProviderError> {
        let tool_id = &self.tool.id;
        let fail = |message: String| ProviderError::Tool(tool_id.clone(), message);
        self.child
            .send_json(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}), tool_id)?;
        loop {
            let Some(raw) = self.child.read_line_deadline(self.deadline, tool_id)? else {
                return Err(fail(format!(
                    "ACP harness closed stdout waiting for id={id} (stderr: {})",
                    self.child.stderr_snippet()
                )));
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let msg: Value = serde_json::from_str(trimmed)
                .map_err(|e| fail(format!("invalid ACP JSON-RPC line: {e}")))?;

            if msg.get("id").and_then(|v| v.as_u64()) == Some(id)
                && (msg.get("result").is_some() || msg.get("error").is_some())
            {
                if let Some(err) = msg.get("error") {
                    return Err(fail(format!("ACP error: {err}")));
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }

            let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
            let params = msg.get("params").cloned().unwrap_or(Value::Null);
            if method == "session/update" {
                self.updates.extend(extract_update_text(&params));
                continue;
            }
            let cb_id = msg.get("id").cloned();
            // A permission request is judged and recorded even if no reply is wanted.
            if cb_id.is_none() && method != "session/request_permission" {
                continue;
            }
            let reply = self.answer(method, &params);
            if let Some(cb_id) = cb_id {
                let reply = match reply {
                    Ok(result) => json!({"jsonrpc": "2.0", "id": cb_id, "result": result}),
                    Err((code, message)) => {
                        json!({"jsonrpc": "2.0", "id": cb_id, "error": {"code": code, "message": message}})
                    }
                };
                self.child.send_json(&reply, tool_id)?;
            }
        }
    }

    /// Carry out one request from the harness: a result, or an error code and message.
    fn answer(&mut self, method: &str, params: &Value) -> Result<Value, (i64, String)> {
        let path = params.get("path").and_then(|p| p.as_str()).unwrap_or("");
        let failed = |e: std::io::Error| (-32000, e.to_string());
        match method {
            "session/request_permission" => {
                let (allowed, decided_by, reason) =
                    evaluate_permission_hook(method, params, self.tool, self.envelope, self.ctx);
                let outcome = select_acp_option(params, allowed);
                self.perms.push(json!({
                    "method": method,
                    "request": params.get("toolCall").cloned().unwrap_or(Value::Null),
                    "allowed": allowed,
                    "decided_by": decided_by,
                    "reason": reason,
                    "outcome": outcome,
                }));
                Ok(json!({"outcome": outcome}))
            }
            "fs/read_text_file" => {
                std::fs::read_to_string(path).map(|content| json!({"content": content})).map_err(failed)
            }
            "fs/write_text_file" => {
                let (allowed, decided_by, reason) =
                    evaluate_permission_hook(method, params, self.tool, self.envelope, self.ctx);
                self.perms.push(json!({
                    "method": method,
                    "path": params.get("path").cloned().unwrap_or(Value::Null),
                    "allowed": allowed,
                    "decided_by": decided_by,
                    "reason": reason,
                }));
                if !allowed {
                    return Err((-32001, reason.unwrap_or_else(|| "blocked by decflow permission policy".into())));
                }
                let content = params.get("content").and_then(|c| c.as_str()).unwrap_or("");
                std::fs::write(path, content).map(|()| json!({})).map_err(failed)
            }
            _ => Err((-32601, format!("unsupported client callback: {method}"))),
        }
    }
}

fn evaluate_permission_hook(
    method: &str,
    params: &Value,
    tool: &ToolSpec,
    envelope: &DelegateEnvelope,
    ctx: &ExecutionContext<'_>,
) -> (bool, String, Option<String>) {
    if ctx.hooks.has_matching(
        HookEventKind::OnPermissionRequest,
        Some(&tool.id),
        Some(&ToolTransport::Acp),
        true,
    ) {
        let hctx = HookContext::new(
            HookEventKind::OnPermissionRequest,
            Some(tool.id.clone()),
            Some(ToolTransport::Acp),
            true,
            if ctx.execution_id.is_empty() {
                envelope.execution_id.clone()
            } else {
                Some(ctx.execution_id.to_string())
            },
            json!({"method": method, "params": params}),
            envelope.clone(),
        );
        let dec = ctx.hooks.evaluate(&hctx, ctx.hook_handler);
        let by = dec.decided_by.unwrap_or_else(|| "hook".into());
        match dec.action {
            HookAction::Allow => return (true, by, dec.reason),
            HookAction::Deny => return (false, by, dec.reason),
            HookAction::EscalateHuman => {
                return (false, by, Some(dec.reason.unwrap_or_else(|| "escalated to human".into())));
            }
            HookAction::Defer => {}
        }
    }
    if ctx.allow_mutating {
        (true, "default:allow_mutating".into(), None)
    } else {
        (
            false,
            "default:allow_mutating=false".into(),
            Some("denied (no matching hook approved and allow_mutating=false)".into()),
        )
    }
}

fn extract_update_text(params: &Value) -> Option<String> {
    let upd = params.get("update").unwrap_or(params);
    // Thoughts, plans and tool output are not the answer.
    if upd.get("sessionUpdate").is_some_and(|kind| kind != "agent_message_chunk") {
        return None;
    }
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

fn select_acp_option(params: &Value, allow: bool) -> Value {
    let options = params.get("options").and_then(|v| v.as_array());
    if allow {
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
