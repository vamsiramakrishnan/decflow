use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::time::Duration;

/// Fetch a remote A2A v1.0 Agent Card (`/.well-known/agent-card.json`).
pub fn fetch_agent_card(base_url: &str, auth_env: Option<&str>) -> Result<Value, ProviderError> {
    let trimmed = base_url.trim_end_matches('/');
    let url = if trimmed.ends_with("agent-card.json") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/.well-known/agent-card.json")
    };
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(30))
        .build();
    let mut req = agent.get(&url);
    if let Some(var) = auth_env {
        let tok = env::var(var).map_err(|_| ProviderError::Auth(format!("env var '{var}' not set")))?;
        req = req.set("Authorization", &format!("Bearer {tok}"));
    }
    match req.call() {
        Ok(r) => r.into_json::<Value>().map_err(|e| ProviderError::Protocol(format!("invalid Agent Card JSON: {e}"))),
        Err(ureq::Error::Status(code, r)) => Err(ProviderError::Transport(format!("HTTP {code} fetching {url}: {}", r.into_string().unwrap_or_default()))),
        Err(ureq::Error::Transport(t)) => Err(ProviderError::Transport(format!("GET {url} failed: {t}"))),
    }
}

/// Invoke a remote Agent2Agent (A2A v1.0) peer over HTTP JSON-RPC 2.0 (`message/send`).
///
/// Privacy invariant: sends strictly `DelegateEnvelope` (Lane 1 + Lane 2 ONLY — zero Lane 3!).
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
    let msg_id = format!("decflow-{}-{}", tool.id, envelope.input_id);
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": msg_id,
                "parts": [
                    { "type": "text", "text": text_part }
                ]
            }
        }
    });

    let mut req = agent.post(url).set("Content-Type", "application/json");
    if let Some(var) = &tool.auth_env {
        let tok = env::var(var).map_err(|_| ProviderError::Auth(format!("env var '{var}' not set")))?;
        req = req.set("Authorization", &format!("Bearer {tok}"));
    }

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
        return Err(ProviderError::Tool(tool.id.clone(), format!("A2A RPC error: {err}")));
    }

    let res = raw.get("result").unwrap_or(&Value::Null);
    let state = res
        .get("status")
        .and_then(|s| s.get("state"))
        .and_then(|v| v.as_str())
        .unwrap_or("completed")
        .to_string();
    let task_id = res.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();

    let mut parts_text = Vec::new();
    // 1. A2A Task artifacts
    if let Some(arts) = res.get("artifacts").and_then(|a| a.as_array()) {
        for art in arts {
            collect_parts_text(art.get("parts"), &mut parts_text);
        }
    }
    // 2. A2A Task status.message
    if parts_text.is_empty() {
        collect_parts_text(res.get("status").and_then(|s| s.get("message")).and_then(|m| m.get("parts")), &mut parts_text);
    }
    // 3. Direct Message response
    if parts_text.is_empty() {
        collect_parts_text(res.get("parts"), &mut parts_text);
    }

    let mut resolved = BTreeMap::new();
    resolved.insert("a2a_state".into(), Value::String(state));
    if !task_id.is_empty() {
        resolved.insert("a2a_task_id".into(), Value::String(task_id));
    }
    let evidence = if parts_text.is_empty() {
        None
    } else {
        Some(parts_text.join("\n"))
    };
    Ok(ToolOutput { evidence, resolved })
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
