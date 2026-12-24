use crate::process::run_command_with_timeout;
use decflow_core::{DelegateEnvelope, Media, ProviderError, ToolExecutor, ToolOutput, ToolSpec};
use serde_json::Value;
use std::collections::BTreeMap;
use std::process::Command;
use std::time::Duration;

/// Safe subprocess executor (`shell=false`) with enforced `timeout_s`, Unix process-group
/// cleanup, and bounded concurrent stderr draining (zero pipe deadlock risk).
#[derive(Debug, Default, Clone)]
pub struct SubprocessExecutor;

impl ToolExecutor for SubprocessExecutor {
    fn execute(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
    ) -> Result<ToolOutput, ProviderError> {
        if tool.cmd.is_empty() {
            return Err(ProviderError::Tool(
                tool.id.clone(),
                "no cmd configured for subprocess tool".into(),
            ));
        }
        let payload = serde_json::to_vec(envelope).map_err(|e| {
            ProviderError::Tool(tool.id.clone(), format!("failed encoding delegate envelope: {e}"))
        })?;

        let mut cmd = Command::new(&tool.cmd[0]);
        cmd.args(&tool.cmd[1..])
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
                format!("timed out after {}s", timeout.as_secs()),
            ));
        }
        if !output.status.success() {
            return Err(ProviderError::Tool(
                tool.id.clone(),
                format!("exit {:?}: {}", output.status.code(), output.stderr_snippet),
            ));
        }

        parse_tool_stdout(&output.stdout)
    }
}

pub(crate) fn parse_tool_stdout(bytes: &[u8]) -> Result<ToolOutput, ProviderError> {
    let raw = String::from_utf8_lossy(bytes).trim().to_string();
    if raw.is_empty() {
        return Ok(ToolOutput {
            evidence: None,
            images: Vec::new(),
            resolved: BTreeMap::new(),
        });
    }
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&raw) {
        let evidence = obj
            .get("evidence")
            .or_else(|| obj.get("summary"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| if obj.contains_key("images") { None } else { Some(raw.clone()) });
        let mut resolved = BTreeMap::new();
        if let Some(Value::Object(res_obj)) = obj.get("resolved") {
            for (k, v) in res_obj {
                resolved.insert(k.clone(), v.clone());
            }
        }
        let images: Vec<Media> = match obj.get("images") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => serde_json::from_value(v.clone())
                .map_err(|e| ProviderError::Protocol(format!("tool 'images' must be [{{mime_type, data}}]: {e}")))?,
        };
        return Ok(ToolOutput { evidence, images, resolved });
    }
    Ok(ToolOutput {
        evidence: Some(raw),
        images: Vec::new(),
        resolved: BTreeMap::new(),
    })
}
