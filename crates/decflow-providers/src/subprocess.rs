use decflow_core::{DelegateEnvelope, ProviderError, ToolExecutor, ToolOutput, ToolSpec};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

/// Safe subprocess / ACP-style executor for `tool` and `coding_agent` nodes.
///
/// Guarantees:
/// - `shell=false` (`Command::new(&cmd[0]).args(&cmd[1..])`)
/// - Stdin receives strictly `DelegateEnvelope` (Lane 1 + Lane 2 ONLY — zero Lane 3!)
/// - Reads structured JSON `{ "evidence": ..., "resolved": ... }` or falls back to raw stdout.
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

        let mut child = Command::new(&tool.cmd[0])
            .args(&tool.cmd[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                ProviderError::Tool(tool.id.clone(), format!("failed spawning '{}': {e}", tool.cmd[0]))
            })?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload).map_err(|e| {
                ProviderError::Tool(tool.id.clone(), format!("failed writing stdin: {e}"))
            })?;
        }

        let output = child.wait_with_output().map_err(|e| {
            ProviderError::Tool(tool.id.clone(), format!("wait failed: {e}"))
        })?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            let snippet: String = err.chars().take(400).collect();
            return Err(ProviderError::Tool(
                tool.id.clone(),
                format!("exit {:?}: {snippet}", output.status.code()),
            ));
        }

        let raw = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if raw.is_empty() {
            return Ok(ToolOutput {
                evidence: None,
                resolved: BTreeMap::new(),
            });
        }

        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            if let Some(obj) = val.as_object() {
                let evidence = obj
                    .get("evidence")
                    .or_else(|| obj.get("summary"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| Some(raw.clone()));
                let mut resolved = BTreeMap::new();
                if let Some(res_obj) = obj.get("resolved").and_then(|v| v.as_object()) {
                    for (k, v) in res_obj {
                        resolved.insert(k.clone(), v.clone());
                    }
                }
                return Ok(ToolOutput { evidence, resolved });
            }
        }

        Ok(ToolOutput {
            evidence: Some(raw),
            resolved: BTreeMap::new(),
        })
    }
}
