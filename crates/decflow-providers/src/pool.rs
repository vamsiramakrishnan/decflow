use crate::process::ManagedRpcChild;
use decflow_core::ProviderError;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MCP_VERSION_LEGACY: &str = "2025-11-25";

struct WarmMcpEntry {
    child: ManagedRpcChild,
    next_id: u64,
}

/// Optional warm child-process pool for stdio MCP servers.
/// Reuses initialized children across repeated tool calls in the same run, avoiding
/// spawn + `initialize` handshake overhead while auto-respawning if a child exits.
#[derive(Clone, Default)]
pub struct StdioMcpPool {
    entries: Arc<Mutex<HashMap<(Vec<String>, Option<String>), WarmMcpEntry>>>,
}

impl StdioMcpPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn call(
        &self,
        cmd_args: &[String],
        cwd: Option<&str>,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, ProviderError> {
        if cmd_args.is_empty() {
            return Err(ProviderError::Tool("mcp".into(), "empty stdio cmd".into()));
        }
        let key = (cmd_args.to_vec(), cwd.map(|s| s.to_string()));
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| ProviderError::Tool("mcp".into(), "pool mutex poisoned".into()))?;

        // Check liveness; respawn cleanly if missing or dead.
        let need_spawn = match guard.get_mut(&key) {
            Some(entry) => !entry.child.is_alive(),
            None => true,
        };
        if need_spawn {
            guard.remove(&key);
            let mut cmd = Command::new(&cmd_args[0]);
            cmd.args(&cmd_args[1..]);
            if let Some(d) = cwd {
                cmd.current_dir(d);
            }
            let mut child = ManagedRpcChild::spawn(cmd, "mcp_pool")?;
            let deadline = Instant::now() + timeout;
            child.send_json(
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
                "mcp_pool",
            )?;
            let _ = read_rpc_response(&child, 1, deadline, "mcp_pool")?;
            let _ = child.send_json(
                &json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
                "mcp_pool",
            );
            guard.insert(key.clone(), WarmMcpEntry { child, next_id: 2 });
        }

        let entry = guard.get_mut(&key).expect("just inserted");
        let id = entry.next_id;
        entry.next_id += 1;
        let deadline = Instant::now() + timeout;
        let res = entry
            .child
            .send_json(&json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}), "mcp_pool")
            .and_then(|_| read_rpc_response(&entry.child, id, deadline, "mcp_pool"));

        if res.is_err() {
            guard.remove(&key);
        }
        res
    }
}

pub fn read_rpc_response(
    child: &ManagedRpcChild,
    target_id: u64,
    deadline: Instant,
    label: &str,
) -> Result<Value, ProviderError> {
    loop {
        let Some(raw) = child.read_line_deadline(deadline, label)? else {
            return Err(ProviderError::Protocol(format!(
                "{label} closed stdout waiting for id={target_id} (stderr: {})",
                child.stderr_snippet()
            )));
        };
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(t)
            .map_err(|e| ProviderError::Protocol(format!("invalid {label} JSON: {e}")))?;
        if v.get("id").and_then(|x| x.as_u64()) == Some(target_id)
            && (v.get("result").is_some() || v.get("error").is_some())
        {
            if let Some(err) = v.get("error") {
                return Err(ProviderError::Protocol(format!("{label} RPC error: {err}")));
            }
            return Ok(v.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}
