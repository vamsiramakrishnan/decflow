use crate::config_cli::{apply_setting, current_workspace, get_config_value, load_resolved};
use crate::{
    build_schema, build_status, exec_decide, exec_replay, exec_route, exec_run, exec_static,
    load_hooks_file, PackInput, RouteArgs, StaticArgs, Vcr,
};
use anyhow::{anyhow, Result};
use decflow_core::{ConfigOverrides, HookContext, HookSpec, HookVerdict, ProviderError};
use decflow_providers::HostRpcCallback;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

/// Run `decflow serve` over stdio JSON-RPC 2.0. A `host_rpc` hook sends the host a
/// `decflow/hook` request and waits for its `HookVerdict` reply on stdin.
pub fn serve_stdio(default_hooks: Vec<HookSpec>, vcr: Vcr) -> Result<()> {
    let reader = Arc::new(Mutex::new(io::stdin()));
    let writer = Arc::new(Mutex::new(io::stdout()));
    let hook_seq = Arc::new(AtomicU64::new(1));

    let rpc_cb: HostRpcCallback = {
        let reader_c = Arc::clone(&reader);
        let writer_c = Arc::clone(&writer);
        let seq_c = Arc::clone(&hook_seq);
        Arc::new(move |hook: &HookSpec, ctx: &HookContext| -> Result<HookVerdict, ProviderError> {
            let req_id = format!("hook-{}", seq_c.fetch_add(1, Ordering::SeqCst));
            let method = match &hook.backend {
                decflow_core::HookBackend::HostRpc { method: Some(m), .. } => m.as_str(),
                _ => "decflow/hook",
            };
            let msg = json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": ctx,
            });
            {
                let mut w = writer_c
                    .lock()
                    .map_err(|_| ProviderError::Tool(hook.id.clone(), "stdout lock poisoned".into()))?;
                writeln!(w, "{msg}")
                    .and_then(|_| w.flush())
                    .map_err(|e| ProviderError::Transport(format!("host_rpc write failed: {e}")))?;
            }
            let mut line = String::new();
            let n = reader_c
                .lock()
                .map_err(|_| ProviderError::Tool(hook.id.clone(), "stdin lock poisoned".into()))?
                .read_line(&mut line)
                .map_err(|e| ProviderError::Transport(format!("host_rpc read failed: {e}")))?;
            if n == 0 {
                return Err(ProviderError::Transport("host closed stdin during decflow/hook".into()));
            }
            let resp: Value = serde_json::from_str(line.trim())
                .map_err(|e| ProviderError::Protocol(format!("invalid host_rpc JSON: {e}")))?;
            if let Some(err) = resp.get("error") {
                return Err(ProviderError::Tool(hook.id.clone(), format!("host_rpc error: {err}")));
            }
            let verdict_val = resp.get("result").cloned().unwrap_or(Value::Null);
            let mut verdict: HookVerdict = serde_json::from_value(verdict_val)
                .map_err(|e| ProviderError::Protocol(format!("invalid host_rpc HookVerdict: {e}")))?;
            if verdict.hook_id.is_empty() {
                verdict.hook_id = hook.id.clone();
            }
            Ok(verdict)
        })
    };

    loop {
        let mut line = String::new();
        let n = reader
            .lock()
            .map_err(|_| anyhow!("stdin lock poisoned"))?
            .read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":e.to_string()}});
                let mut w = writer.lock().map_err(|_| anyhow!("stdout lock poisoned"))?;
                writeln!(w, "{err}")?;
                w.flush()?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(json!({}));

        let text = |key: &str| params.get(key).and_then(|v| v.as_str());
        let flag = |key: &str| params.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
        let input = || PackInput {
            pack: PathBuf::from(text("pack").unwrap_or("")),
            inputs: vec![text("input").unwrap_or("").to_string()],
            attest: Vec::new(),
        };

        // `?` inside a method ends that request with an error reply, not the server.
        let result: Result<Value> = (|| match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2026-01",
                "serverInfo": {"name": "decflow", "version": env!("CARGO_PKG_VERSION")},
                "capabilities": {
                    "methods": ["status", "decide", "cascade", "dag", "route", "replay", "run", "schema", "config/resolve", "config/get", "config/set"],
                    "bidirectional_hooks": ["decflow/hook"]
                },
            })),
            "status" => Ok(build_status()),
            "schema" => Ok(build_schema()),
            "config/resolve" => {
                let (_, _, res) = load_resolved(&ConfigOverrides::default())?;
                Ok(serde_json::to_value(res)?)
            }
            "config/get" => {
                let (_, _, res) = load_resolved(&ConfigOverrides::default())?;
                get_config_value(&res, text("key").unwrap_or(""))
            }
            "config/set" => {
                let (key, value) = (text("key").unwrap_or(""), text("value").unwrap_or(""));
                let per_ws = flag("workspace");
                let (store, mut settings, _) = load_resolved(&ConfigOverrides::default())?;
                apply_setting(&mut settings, &current_workspace(), per_ws, key, value)?;
                store.save_settings(&settings).map_err(|e| anyhow!(e))?;
                Ok(json!({"ok": true, "key": key, "value": value, "workspace": per_ws}))
            }
            "decide" => {
                let opts: BTreeMap<String, String> = params
                    .get("options")
                    .cloned()
                    .ok_or_else(|| anyhow!("missing 'options'"))
                    .and_then(|v| serde_json::from_value(v).map_err(|e| anyhow!(e)))?;
                let model = text("model").unwrap_or("gemini-decision-2");
                exec_decide(input().inputs, text("question").unwrap_or(""), opts, model, None, &vcr)
            }
            "cascade" | "dag" => exec_static(method, StaticArgs {
                input: input(),
                frontier: Default::default(),
                session: None,
                vcr: vcr.clone(),
                progress: false,
                verbose: flag("verbose"),
            }),
            "route" => {
                let mut hooks = default_hooks.clone();
                if let Some(path) = text("hooks") {
                    hooks.extend(load_hooks_file(Path::new(path))?);
                }
                let args = RouteArgs {
                    input: input(),
                    goal: text("goal").map(str::to_string),
                    allow_mutating: flag("allow_mutating"),
                    resume: text("resume").map(str::to_string),
                    vcr: vcr.clone(),
                    verbose: flag("verbose"),
                    ..Default::default()
                };
                exec_route(args, hooks, Some(Arc::clone(&rpc_cb)))
            }
            "replay" => {
                let pack = text("pack").unwrap_or("replayed");
                exec_replay(text("session_id").unwrap_or(""), pack, text("hooks").map(Path::new))
            }
            "run" => exec_run(input(), None, flag("verbose")),
            other => Err(anyhow!("unknown method '{other}'")),
        })();

        let resp = match result {
            Ok(val) => json!({"jsonrpc": "2.0", "id": id, "result": val}),
            Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": e.to_string()}}),
        };
        let mut w = writer.lock().map_err(|_| anyhow!("stdout lock poisoned"))?;
        writeln!(w, "{resp}")?;
        w.flush()?;
    }
    Ok(())
}
