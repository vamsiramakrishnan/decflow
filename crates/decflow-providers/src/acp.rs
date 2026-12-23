use crate::process::ManagedRpcChild;
use decflow_core::{
    DelegateEnvelope, ExecutionContext, HookAction, HookChain, HookContext, HookEventKind,
    ProviderError, StaticHookHandler, ToolOutput, ToolSpec, ToolTransport,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::process::Command;
use std::time::{Duration, Instant};

/// Bidirectional Agent Client Protocol (ACP) client over stdio JSON-RPC 2.0.
///
/// Design principles:
/// - Transport stays policy-agnostic: NO hardcoded security/injection heuristics inside ACP.
/// - Permissions (`session/request_permission` and `fs/write_text_file`) are dynamically
///   evaluated by the caller's `HookChain` (`HookEventKind::OnPermissionRequest`), supporting
///   command scripts, HTTP webhooks, host RPC callbacks (`decflow serve`), or user-authored
///   decision packs. Falls back to `allow_mutating` when no hook matches or all hooks defer.
/// - Strictly forwards `DelegateEnvelope` (Lane 1 + Lane 2 only — zero Lane-3 leak).
/// - Uses `ManagedRpcChild` for bounded concurrent stderr draining and enforced `timeout_s`,
///   sending ACP `session/cancel` before killing a timed-out harness.
pub fn run_acp_tool(
    tool: &ToolSpec,
    envelope: &DelegateEnvelope,
    allow_mutating: bool,
) -> Result<ToolOutput, ProviderError> {
    let empty_hooks = HookChain::default();
    let static_handler = StaticHookHandler;
    let ctx = ExecutionContext {
        allow_mutating,
        execution_id: envelope.execution_id.as_deref().unwrap_or(""),
        hooks: &empty_hooks,
        hook_handler: &static_handler,
    };
    run_acp_tool_with_context(tool, envelope, &ctx)
}

pub fn run_acp_tool_with_context(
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

    let mut cmd = Command::new(&tool.cmd[0]);
    cmd.args(&tool.cmd[1..]);
    if let Some(cwd) = &tool.cwd {
        cmd.current_dir(cwd);
    }

    let timeout = Duration::from_secs(tool.timeout_s.unwrap_or(120));
    let deadline = Instant::now() + timeout;
    let mut child = ManagedRpcChild::spawn(cmd, &tool.id)?;
    let has_perm_hook = ctx.hooks.has_matching(
        HookEventKind::OnPermissionRequest,
        Some(&tool.id),
        Some(&ToolTransport::Acp),
        true,
    );
    let advertise_write = ctx.allow_mutating || has_perm_hook;

    let mut updates = Vec::new();
    let mut perms = Vec::new();

    // 1. initialize
    child.send_json(
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": { "readTextFile": true, "writeTextFile": advertise_write }
                },
                "clientInfo": { "name": "decflow", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
        &tool.id,
    )?;
    let _init = read_acp_until_id(&mut child, 1, deadline, tool, envelope, ctx, None, &mut updates, &mut perms)?;

    // 2. session/new
    let cwd = tool
        .cwd
        .clone()
        .or_else(|| std::env::current_dir().ok().map(|p| p.display().to_string()))
        .unwrap_or_else(|| ".".into());
    child.send_json(
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": { "cwd": cwd, "mcpServers": [] }
        }),
        &tool.id,
    )?;
    let sess = read_acp_until_id(&mut child, 2, deadline, tool, envelope, ctx, None, &mut updates, &mut perms)?;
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
    child.send_json(
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": prompt_text }]
            }
        }),
        &tool.id,
    )?;
    let prompt_res = match read_acp_until_id(
        &mut child,
        3,
        deadline,
        tool,
        envelope,
        ctx,
        Some(&session_id),
        &mut updates,
        &mut perms,
    ) {
        Ok(r) => r,
        Err(err) => {
            let _ = child.send_json(
                &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": session_id}}),
                &tool.id,
            );
            child.kill();
            return Err(err);
        }
    };

    child.shutdown();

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
    Ok(ToolOutput { evidence, images: Vec::new(), resolved })
}

#[allow(clippy::too_many_arguments)]
fn read_acp_until_id(
    child: &mut ManagedRpcChild,
    target_id: u64,
    deadline: Instant,
    tool: &ToolSpec,
    envelope: &DelegateEnvelope,
    ctx: &ExecutionContext<'_>,
    _session_id: Option<&str>,
    updates: &mut Vec<String>,
    perms: &mut Vec<Value>,
) -> Result<Value, ProviderError> {
    loop {
        let Some(raw) = child.read_line_deadline(deadline, &tool.id)? else {
            return Err(ProviderError::Tool(
                tool.id.clone(),
                format!(
                    "ACP harness closed stdout waiting for id={target_id} (stderr: {})",
                    child.stderr_snippet()
                ),
            ));
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = serde_json::from_str(trimmed).map_err(|e| {
            ProviderError::Tool(tool.id.clone(), format!("invalid ACP JSON-RPC line: {e}"))
        })?;

        if msg.get("id").and_then(|v| v.as_u64()) == Some(target_id)
            && (msg.get("result").is_some() || msg.get("error").is_some())
        {
            if let Some(err) = msg.get("error") {
                return Err(ProviderError::Tool(tool.id.clone(), format!("ACP error: {err}")));
            }
            return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
        }

        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let cb_id = msg.get("id").cloned();
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        if method == "session/update" {
            if let Some(txt) = extract_update_text(&params) {
                updates.push(txt);
            }
        } else if method == "session/request_permission" {
            let (allowed, decided_by, reason) = evaluate_permission_hook(
                "session/request_permission",
                &params,
                tool,
                envelope,
                ctx,
            );
            let outcome = select_acp_option(&params, allowed);
            perms.push(json!({
                "method": "session/request_permission",
                "request": params.get("toolCall").cloned().unwrap_or(Value::Null),
                "allowed": allowed,
                "decided_by": decided_by,
                "reason": reason,
                "outcome": outcome,
            }));
            if let Some(id_val) = cb_id {
                child.send_json(
                    &json!({"jsonrpc": "2.0", "id": id_val, "result": {"outcome": outcome}}),
                    &tool.id,
                )?;
            }
        } else if method == "fs/read_text_file" {
            if let Some(id_val) = cb_id {
                let path_str = params.get("path").and_then(|p| p.as_str()).unwrap_or("");
                match std::fs::read_to_string(path_str) {
                    Ok(content) => {
                        child.send_json(
                            &json!({"jsonrpc": "2.0", "id": id_val, "result": {"content": content}}),
                            &tool.id,
                        )?;
                    }
                    Err(e) => {
                        child.send_json(
                            &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32000, "message": e.to_string()}}),
                            &tool.id,
                        )?;
                    }
                }
            }
        } else if method == "fs/write_text_file" {
            if let Some(id_val) = cb_id {
                let (allowed, decided_by, reason) = evaluate_permission_hook(
                    "fs/write_text_file",
                    &params,
                    tool,
                    envelope,
                    ctx,
                );
                perms.push(json!({
                    "method": "fs/write_text_file",
                    "path": params.get("path").cloned().unwrap_or(Value::Null),
                    "allowed": allowed,
                    "decided_by": decided_by,
                    "reason": reason,
                }));
                if !allowed {
                    let msg_txt = reason.unwrap_or_else(|| "blocked by decflow permission policy".into());
                    child.send_json(
                        &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32001, "message": msg_txt}}),
                        &tool.id,
                    )?;
                } else {
                    let path_str = params.get("path").and_then(|p| p.as_str()).unwrap_or("");
                    let content = params.get("content").and_then(|c| c.as_str()).unwrap_or("");
                    match std::fs::write(path_str, content) {
                        Ok(()) => child.send_json(
                            &json!({"jsonrpc": "2.0", "id": id_val, "result": {}}),
                            &tool.id,
                        )?,
                        Err(e) => child.send_json(
                            &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32000, "message": e.to_string()}}),
                            &tool.id,
                        )?,
                    }
                }
            }
        } else if let Some(id_val) = cb_id {
            child.send_json(
                &json!({"jsonrpc": "2.0", "id": id_val, "error": {"code": -32601, "message": format!("unsupported client callback: {method}")}}),
                &tool.id,
            )?;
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
        match dec.action {
            HookAction::Allow => {
                return (true, dec.decided_by.unwrap_or_else(|| "hook".into()), dec.reason);
            }
            HookAction::Deny => {
                return (false, dec.decided_by.unwrap_or_else(|| "hook".into()), dec.reason);
            }
            HookAction::EscalateHuman => {
                return (
                    false,
                    dec.decided_by.unwrap_or_else(|| "hook".into()),
                    Some(dec.reason.unwrap_or_else(|| "escalated to human".into())),
                );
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
