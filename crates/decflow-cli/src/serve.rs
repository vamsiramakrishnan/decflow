use anyhow::{anyhow, Result};
use decflow_core::{
    parse_pack, replay_router, replay_router_with_hooks, HookChain, HookContext, HookPolicyPack,
    HookSpec, HookVerdict, ProviderError, SessionStore,
};
use decflow_providers::{CompositeHookHandler, HostRpcCallback, JsonlSessionStore, VcrMode};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

/// Run `decflow serve` over stdio JSON-RPC 2.0 with **bidirectional `decflow/hook` callbacks**!
/// When a hook uses `backend = { type = "host_rpc" }`, `decflow` sends a JSON-RPC request
/// to the parent coding agent / IDE and waits for its `HookVerdict` reply on stdin.
pub fn serve_stdio<FDec, FCas, FDag, FRou, FRun>(
    default_hooks: Vec<HookSpec>,
    default_vcr_mode: VcrMode,
    vcr_dir: PathBuf,
    status_fn: impl Fn() -> Value,
    schema_fn: impl Fn() -> Value,
    exec_decide_fn: FDec,
    exec_cascade_fn: FCas,
    exec_dag_fn: FDag,
    exec_route_fn: FRou,
    exec_run_fn: FRun,
) -> Result<()>
where
    FDec: Fn(&str, &str, BTreeMap<String, String>, &str, Option<String>, VcrMode, PathBuf) -> Result<Value>,
    FCas: Fn(&Path, &str, Option<String>, bool, VcrMode, PathBuf, bool) -> Result<Value>,
    FDag: Fn(&Path, &str, Option<String>, bool, VcrMode, PathBuf, bool) -> Result<Value>,
    FRou: Fn(
        &Path,
        &str,
        Option<String>,
        bool,
        Option<String>,
        Option<String>,
        bool,
        Vec<HookSpec>,
        Option<HostRpcCallback>,
        VcrMode,
        PathBuf,
        bool,
    ) -> Result<Value>,
    FRun: Fn(&Path, &str, Option<String>, bool) -> Result<Value>,
{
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
            "status" => Ok(status_fn()),
            "schema" => Ok(schema_fn()),
            "config/resolve" => {
                let (_, _, res) = crate::config_cli::load_resolved(&decflow_core::ConfigOverrides::default())?;
                Ok(serde_json::to_value(res)?)
            }
            "config/get" => {
                let key = params.get("key").and_then(|v| v.as_str()).unwrap_or("");
                let (_, _, res) = crate::config_cli::load_resolved(&decflow_core::ConfigOverrides::default())?;
                crate::config_cli::get_config_value(&res, key)
            }
            "config/set" => {
                let key = params.get("key").and_then(|v| v.as_str()).unwrap_or("");
                let value = params.get("value").and_then(|v| v.as_str()).unwrap_or("");
                let per_ws = params.get("workspace").and_then(|v| v.as_bool()).unwrap_or(false);
                let (store, mut settings, _) = crate::config_cli::load_resolved(&decflow_core::ConfigOverrides::default())?;
                let ws = crate::config_cli::current_workspace();
                crate::config_cli::apply_setting(&mut settings, &ws, per_ws, key, value)?;
                store.save_settings(&settings).map_err(|e| anyhow!(e))?;
                Ok(json!({"ok": true, "key": key, "value": value, "workspace": per_ws}))
            }
            "decide" => {
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let question = params.get("question").and_then(|v| v.as_str()).unwrap_or("");
                let model = params.get("model").and_then(|v| v.as_str()).unwrap_or("gemini-decision-2");
                let opts: BTreeMap<String, String> = params
                    .get("options")
                    .cloned()
                    .ok_or_else(|| anyhow!("missing 'options'"))
                    .and_then(|v| serde_json::from_value(v).map_err(|e| anyhow!(e)))?;
                exec_decide_fn(input, question, opts, model, None, default_vcr_mode, vcr_dir.clone())
            }
            "cascade" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                exec_cascade_fn(&pack, input, None, verbose, default_vcr_mode, vcr_dir.clone(), false)
            }
            "dag" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                exec_dag_fn(&pack, input, None, verbose, default_vcr_mode, vcr_dir.clone(), false)
            }
            "route" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let goal = params.get("goal").and_then(|v| v.as_str()).map(|s| s.to_string());
                let allow_mut = params.get("allow_mutating").and_then(|v| v.as_bool()).unwrap_or(false);
                let resume = params.get("resume").and_then(|v| v.as_str()).map(|s| s.to_string());
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut merged_hooks = default_hooks.clone();
                if let Some(hp) = params.get("hooks").and_then(|v| v.as_str()) {
                    let raw = fs::read_to_string(hp)?;
                    let ext = Path::new(hp).extension().and_then(|e| e.to_str()).unwrap_or("toml");
                    let pol: HookPolicyPack = parse_pack(&raw, ext).map_err(|e| anyhow!(e))?;
                    merged_hooks.extend(pol.hooks);
                }
                exec_route_fn(
                    &pack,
                    input,
                    goal,
                    allow_mut,
                    None,
                    resume,
                    verbose,
                    merged_hooks,
                    Some(Arc::clone(&rpc_cb)),
                    default_vcr_mode,
                    vcr_dir.clone(),
                    false,
                )
            }
            "replay" => {
                let sid = params.get("session_id").and_then(|v| v.as_str()).unwrap_or("");
                let pack = params.get("pack").and_then(|v| v.as_str()).unwrap_or("replayed");
                let store = JsonlSessionStore::open(sid).map_err(|e| anyhow!(e))?;
                let events = store.load_all().map_err(|e| anyhow!(e))?;
                if let Some(hp) = params.get("hooks").and_then(|v| v.as_str()) {
                    let raw = fs::read_to_string(hp)?;
                    let ext = Path::new(hp).extension().and_then(|e| e.to_str()).unwrap_or("toml");
                    let pol: HookPolicyPack = parse_pack(&raw, ext).map_err(|e| anyhow!(e))?;
                    let chain = HookChain::new(pol.hooks);
                    let handler = CompositeHookHandler::new()
                        .with_base_dir(Path::new(hp).parent().unwrap_or_else(|| Path::new(".")));
                    let rep = replay_router_with_hooks(pack, &events, &chain, &handler);
                    Ok(json!({"session_id": sid, "replayed": true, "shadow": true, "report": rep}))
                } else {
                    Ok(json!({"session_id": sid, "replayed": true, "events": events.len(), "result": replay_router(pack, &events)}))
                }
            }
            "run" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                exec_run_fn(&pack, input, None, verbose)
            }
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
