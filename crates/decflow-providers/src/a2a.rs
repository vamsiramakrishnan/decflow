use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::time::Duration;

/// Add `Authorization: Bearer $auth_env`, if the tool or server names a variable.
pub(crate) fn bearer(req: ureq::Request, auth_env: Option<&str>) -> Result<ureq::Request, ProviderError> {
    let Some(var) = auth_env else { return Ok(req) };
    let tok = env::var(var).map_err(|_| ProviderError::Auth(format!("env var '{var}' not set")))?;
    Ok(req.set("Authorization", &format!("Bearer {tok}")))
}

/// Fetch a remote A2A Agent Card (`/.well-known/agent-card.json`, falling back to
/// legacy ADK `/.well-known/agent.json`).
pub fn fetch_agent_card(base_url: &str, auth_env: Option<&str>) -> Result<Value, ProviderError> {
    let trimmed = base_url.trim_end_matches('/');
    let candidates = if trimmed.ends_with("agent-card.json") || trimmed.ends_with("agent.json") {
        vec![trimmed.to_string()]
    } else {
        vec![
            format!("{trimmed}/.well-known/agent-card.json"),
            format!("{trimmed}/.well-known/agent.json"),
        ]
    };

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(30))
        .build();
    let mut last_err = None;

    for url in candidates {
        let mut req = agent.get(&url);
        req = bearer(req, auth_env)?;
        match req.call() {
            Ok(r) => {
                return r
                    .into_json::<Value>()
                    .map_err(|e| ProviderError::Protocol(format!("invalid Agent Card JSON: {e}")));
            }
            Err(ureq::Error::Status(code, r)) => {
                last_err = Some(ProviderError::Transport(format!(
                    "HTTP {code} fetching {url}: {}",
                    r.into_string().unwrap_or_default()
                )));
            }
            Err(ureq::Error::Transport(t)) => {
                last_err = Some(ProviderError::Transport(format!("GET {url} failed: {t}")));
            }
        }
    }
    Err(last_err.unwrap_or_else(|| ProviderError::Transport("failed fetching agent card".into())))
}

/// Invoke a remote Agent2Agent peer (including Google ADK `to_a2a()` / `adk api_server --a2a`).
///
/// Supports both:
/// - **A2A v1.0** (`SendMessage`, `A2A-Version: 1.0`, `ROLE_USER`, `Part { text }` without `kind`)
/// - **A2A v0.3 / legacy ADK** (`message/send`, `role: "user"`, `TextPart { kind: "text", text }`)
///
/// Auto-falls back in `a2a_mode = "auto"` (default) and passes `contextId` for ADK session continuity.
///
/// Privacy invariant: sends strictly `DelegateEnvelope` (Lane 1 + Lane 2 ONLY — no Lane 3).
pub fn run_a2a_tool(tool: &ToolSpec, envelope: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
    let url = tool.url.as_deref().ok_or_else(|| {
        ProviderError::Tool(tool.id.clone(), "A2A transport requires `url`".into())
    })?;
    let timeout = Duration::from_secs(tool.timeout_s.unwrap_or(60));
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(timeout)
        .timeout_write(Duration::from_secs(30))
        .build();

    let env_json = serde_json::to_string(envelope).unwrap_or_default();
    let text_part = match &tool.prompt {
        Some(p) => format!("{p}\n\n{env_json}"),
        None => env_json,
    };
    let msg_id = envelope
        .execution_id
        .clone()
        .unwrap_or_else(|| format!("decflow-{}-{}", tool.id, envelope.input_id));
    let context_id = tool
        .a2a_context_id
        .clone()
        .unwrap_or_else(|| envelope.input_id.clone());
    let mode = tool.a2a_mode.as_deref().unwrap_or("auto");

    let send_rpc = |use_v1: bool| -> Result<Value, ProviderError> {
        let (method, role, part) = if use_v1 {
            ("SendMessage", "ROLE_USER", json!({ "text": text_part }))
        } else {
            ("message/send", "user", json!({ "kind": "text", "text": text_part }))
        };
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {
                "message": {
                    "role": role,
                    "messageId": msg_id,
                    "contextId": context_id,
                    "parts": [part]
                }
            }
        });
        let mut req = agent.post(url).set("Content-Type", "application/json");
        if use_v1 {
            req = req.set("A2A-Version", "1.0");
        }
        req = bearer(req, tool.auth_env.as_deref())?;
        let raw: Value = match req.send_json(body) {
            Ok(r) => r.into_json::<Value>().map_err(|e| ProviderError::Protocol(format!("invalid A2A JSON: {e}")))?,
            Err(ureq::Error::Status(code, r)) => {
                return Err(ProviderError::Transport(format!("A2A HTTP {code} from {url}: {}", r.into_string().unwrap_or_default())));
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(ProviderError::Transport(format!("A2A POST {url} failed: {t}")));
            }
        };
        if let Some(err) = raw.get("error") {
            return Err(ProviderError::Protocol(format!("A2A RPC error: {err}")));
        }
        Ok(raw)
    };

    let raw = match mode {
        "v1" => send_rpc(true)?,
        "legacy" => send_rpc(false)?,
        _ => match send_rpc(true) {
            Ok(r) => r,
            Err(ProviderError::Protocol(e))
                if e.contains("-32601") || e.contains("-32602") || e.to_ascii_lowercase().contains("not found") =>
            {
                send_rpc(false)?
            }
            Err(ProviderError::Transport(e)) if e.contains("400") || e.contains("422") => send_rpc(false)?,
            Err(other) => return Err(other),
        },
    };

    let res = raw.get("result").unwrap_or(&Value::Null);
    let raw_state = res
        .get("status")
        .and_then(|s| s.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or("completed");
    let state = normalize_a2a_state(raw_state);
    let task_id = res.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();

    let mut parts_text = Vec::new();
    if let Some(arts) = res.get("artifacts").and_then(|a| a.as_array()) {
        for art in arts {
            collect_parts_text(art.get("parts"), &mut parts_text);
        }
    }
    if parts_text.is_empty() {
        collect_parts_text(
            res.get("status")
                .and_then(|s| s.get("message"))
                .and_then(|m| m.get("parts")),
            &mut parts_text,
        );
    }
    if parts_text.is_empty() {
        collect_parts_text(res.get("parts"), &mut parts_text);
    }

    let mut resolved = BTreeMap::new();
    resolved.insert("a2a_state".into(), Value::String(state));
    resolved.insert("a2a_context_id".into(), Value::String(context_id));
    if !task_id.is_empty() {
        resolved.insert("a2a_task_id".into(), Value::String(task_id));
    }
    let evidence = if parts_text.is_empty() {
        None
    } else {
        Some(parts_text.join("\n"))
    };
    Ok(ToolOutput { evidence, images: Vec::new(), resolved })
}

fn normalize_a2a_state(s: &str) -> String {
    match s {
        "TASK_STATE_COMPLETED" => "completed".into(),
        "TASK_STATE_WORKING" => "working".into(),
        "TASK_STATE_INPUT_REQUIRED" => "input-required".into(),
        "TASK_STATE_FAILED" => "failed".into(),
        "TASK_STATE_CANCELED" | "TASK_STATE_CANCELLED" => "canceled".into(),
        other => other.to_string(),
    }
}

fn collect_parts_text(parts: Option<&Value>, out: &mut Vec<String>) {
    if let Some(arr) = parts.and_then(|v| v.as_array()) {
        for p in arr {
            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                out.push(t.to_string());
            } else if let Some(d) = p.get("data") {
                out.push(serde_json::to_string(d).unwrap_or_default());
            }
        }
    }
}
