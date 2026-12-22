use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

/// Execute a local bash command (`/bin/bash -c <command>`) configured in a declarative pack.
///
/// Safety notes:
/// - Only executed when `ToolRouter` explicitly permits the tool (`mutating=true` is hidden
///   unless `--allow-mutating` is passed).
/// - Stdin receives strictly `DelegateEnvelope` (Lane 1 + Lane 2 ONLY — zero Lane 3!).
/// - `DECFLOW_INPUT_ID` and `DECFLOW_TOOL_ID` are exported for convenience.
pub fn run_bash_tool(tool: &ToolSpec, envelope: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
    let script = tool
        .command
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ProviderError::Tool(tool.id.clone(), "bash transport requires `command`".into()))?;

    let payload = serde_json::to_vec(envelope)
        .map_err(|e| ProviderError::Tool(tool.id.clone(), format!("encode envelope failed: {e}")))?;

    let mut cmd = Command::new("/bin/bash");
    cmd.args(["-c", script])
        .env("DECFLOW_INPUT_ID", &envelope.input_id)
        .env("DECFLOW_TOOL_ID", &tool.id)
        .env("DECFLOW_MODE", &envelope.mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(cwd) = &tool.cwd {
        cmd.current_dir(cwd);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| ProviderError::Tool(tool.id.clone(), format!("failed spawning /bin/bash: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&payload);
    }

    let output = child
        .wait_with_output()
        .map_err(|e| ProviderError::Tool(tool.id.clone(), format!("bash wait failed: {e}")))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        let snippet: String = err.chars().take(400).collect();
        return Err(ProviderError::Tool(
            tool.id.clone(),
            format!("bash exit {:?}: {snippet}", output.status.code()),
        ));
    }

    let raw = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if raw.is_empty() {
        return Ok(ToolOutput {
            evidence: None,
            resolved: BTreeMap::new(),
        });
    }
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&raw) {
        let evidence = obj
            .get("evidence")
            .or_else(|| obj.get("summary"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| Some(raw.clone()));
        let mut resolved = BTreeMap::new();
        if let Some(Value::Object(rmap)) = obj.get("resolved") {
            for (k, v) in rmap {
                resolved.insert(k.clone(), v.clone());
            }
        }
        return Ok(ToolOutput { evidence, resolved });
    }
    Ok(ToolOutput {
        evidence: Some(raw),
        resolved: BTreeMap::new(),
    })
}
