use crate::process::run_command_with_timeout;
use crate::subprocess::parse_tool_stdout;
use decflow_core::{DelegateEnvelope, ProviderError, ToolOutput, ToolSpec};
use std::process::Command;
use std::time::Duration;

/// Execute a local bash command (`/bin/bash -c <command>`) configured in a declarative pack.
///
/// Hardening:
/// - Enforces `tool.timeout_s` with Unix process-group kill.
/// - Drains `stderr` concurrently into a bounded 64 KiB ring buffer (no deadlock).
/// - Stdin receives strictly `DelegateEnvelope` (Lane 1 + Lane 2 ONLY — zero Lane 3!).
/// - Exports `DECFLOW_INPUT_ID`, `DECFLOW_TOOL_ID`, `DECFLOW_MODE`, and `DECFLOW_EXECUTION_ID`.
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
        .env("DECFLOW_MODE", &envelope.mode);
    if let Some(eid) = &envelope.execution_id {
        cmd.env("DECFLOW_EXECUTION_ID", eid);
    }
    if let Some(cwd) = &tool.cwd {
        cmd.current_dir(cwd);
    }

    let timeout = Duration::from_secs(tool.timeout_s.unwrap_or(60));
    let output = run_command_with_timeout(cmd, &payload, timeout, &tool.id)?;
    if output.timed_out {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            format!("bash timed out after {}s", timeout.as_secs()),
        ));
    }
    if !output.status.success() {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            format!("bash exit {:?}: {}", output.status.code(), output.stderr_snippet),
        ));
    }
    parse_tool_stdout(&output.stdout)
}
