use crate::gemini::GeminiProvider;
use crate::llm::MultiFrontierProvider;
use crate::process::run_command_with_timeout;
use decflow_core::{
    matches_outcome_predicate, parse_pack, run_cascade, CascadePack, EvidenceItem, HookBackend,
    HookContext, HookHandler, HookSpec, HookVerdict, ProvenanceLedger, ProviderError,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

pub type HostRpcCallback =
    Arc<dyn Fn(&HookSpec, &HookContext) -> Result<HookVerdict, ProviderError> + Send + Sync>;
pub type CustomHookFn =
    Arc<dyn Fn(&HookSpec, &HookContext) -> Result<HookVerdict, ProviderError> + Send + Sync>;

/// Modular, pluggable native `HookHandler` dispatching dynamic hooks defined by packs or hosts:
///   - `Allow` / `Deny` / `EscalateHuman` (static rules)
///   - `Command` (`shell=false`, stdin JSON `decflow.hook.v1`, stdout JSON `HookVerdict`, timeout enforced)
///   - `Http` (POST webhook, optional Bearer token from `auth_env`, timeout enforced)
///   - `HostRpc` (bidirectional callback into parent coding agent/IDE via `decflow serve`)
///   - `DecisionPack` (optional user-authored `CascadePack` TOML/JSON executed via `MultiFrontierProvider`)
///   - Custom in-process hooks registered via `register_custom(hook_id, fn)`
#[derive(Clone, Default)]
pub struct CompositeHookHandler {
    base_dir: Option<PathBuf>,
    host_rpc: Option<HostRpcCallback>,
    custom: HashMap<String, CustomHookFn>,
    provider: Option<Arc<MultiFrontierProvider>>,
}

impl CompositeHookHandler {
    pub fn new() -> Self {
        Self {
            base_dir: None,
            host_rpc: None,
            custom: HashMap::new(),
            provider: Some(Arc::new(MultiFrontierProvider::from_env())),
        }
    }

    pub fn with_base_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.base_dir = Some(dir.into());
        self
    }

    pub fn with_host_rpc(mut self, cb: HostRpcCallback) -> Self {
        self.host_rpc = Some(cb);
        self
    }

    pub fn with_gemini(mut self, provider: Arc<GeminiProvider>) -> Self {
        let _ = provider;
        self.provider = Some(Arc::new(MultiFrontierProvider::from_env()));
        self
    }

    pub fn with_multi_provider(mut self, provider: Arc<MultiFrontierProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    pub fn register_custom(mut self, hook_id: impl Into<String>, f: CustomHookFn) -> Self {
        self.custom.insert(hook_id.into(), f);
        self
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(base) = &self.base_dir {
            base.join(p)
        } else {
            p.to_path_buf()
        }
    }
}

impl HookHandler for CompositeHookHandler {
    fn invoke(&self, hook: &HookSpec, ctx: &HookContext) -> Result<HookVerdict, ProviderError> {
        if let Some(custom_fn) = self.custom.get(&hook.id) {
            return custom_fn(hook, ctx);
        }
        match &hook.backend {
            HookBackend::Allow => Ok(HookVerdict::allow(&hook.id)),
            HookBackend::Deny { reason } => Ok(HookVerdict::deny(
                &hook.id,
                reason.clone().unwrap_or_else(|| "denied by hook".into()),
            )),
            HookBackend::EscalateHuman { reason } => Ok(HookVerdict::escalate(
                &hook.id,
                reason.clone().unwrap_or_else(|| "escalated by hook".into()),
            )),
            HookBackend::Command { cmd, cwd, timeout_s } => {
                if cmd.is_empty() {
                    return Err(ProviderError::Tool(hook.id.clone(), "hook command is empty".into()));
                }
                let mut command = Command::new(&cmd[0]);
                command.args(&cmd[1..]);
                if let Some(d) = cwd {
                    command.current_dir(d);
                } else if let Some(base) = &self.base_dir {
                    command.current_dir(base);
                }
                let payload = serde_json::to_vec(ctx)
                    .map_err(|e| ProviderError::Protocol(format!("hook JSON encode failed: {e}")))?;
                let timeout = Duration::from_secs(timeout_s.unwrap_or(15));
                let out = run_command_with_timeout(command, &payload, timeout, &hook.id)?;
                if out.timed_out {
                    return Err(ProviderError::Tool(
                        hook.id.clone(),
                        format!("hook timed out after {}s", timeout.as_secs()),
                    ));
                }
                if !out.status.success() {
                    return Err(ProviderError::Tool(
                        hook.id.clone(),
                        format!("hook exit {:?}: {}", out.status.code(), out.stderr_snippet),
                    ));
                }
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let mut verdict: HookVerdict = serde_json::from_str(&raw).map_err(|e| {
                    ProviderError::Protocol(format!("invalid hook verdict JSON from '{}': {e} (got '{raw}')", hook.id))
                })?;
                if verdict.hook_id.is_empty() {
                    verdict.hook_id = hook.id.clone();
                }
                Ok(verdict)
            }
            HookBackend::Http { url, auth_env, timeout_s } => {
                let timeout = Duration::from_secs(timeout_s.unwrap_or(15));
                let agent = ureq::AgentBuilder::new()
                    .timeout_connect(Duration::from_secs(5))
                    .timeout_read(timeout)
                    .timeout_write(Duration::from_secs(10))
                    .build();
                let mut req = agent.post(url).set("Content-Type", "application/json");
                if let Some(var) = auth_env {
                    let tok = env::var(var)
                        .map_err(|_| ProviderError::Auth(format!("hook auth env '{var}' not set")))?;
                    req = req.set("Authorization", &format!("Bearer {tok}"));
                }
                let body: Value = match req.send_json(serde_json::to_value(ctx).unwrap_or(Value::Null)) {
                    Ok(r) => r
                        .into_json()
                        .map_err(|e| ProviderError::Protocol(format!("invalid HTTP hook JSON: {e}")))?,
                    Err(ureq::Error::Status(code, r)) => {
                        return Err(ProviderError::Transport(format!(
                            "HTTP hook {code} from {url}: {}",
                            r.into_string().unwrap_or_default()
                        )));
                    }
                    Err(ureq::Error::Transport(t)) => {
                        return Err(ProviderError::Transport(format!("HTTP hook {url} failed: {t}")));
                    }
                };
                let mut verdict: HookVerdict = serde_json::from_value(body)
                    .map_err(|e| ProviderError::Protocol(format!("invalid HTTP HookVerdict: {e}")))?;
                if verdict.hook_id.is_empty() {
                    verdict.hook_id = hook.id.clone();
                }
                Ok(verdict)
            }
            HookBackend::HostRpc { .. } => {
                let Some(cb) = &self.host_rpc else {
                    return Err(ProviderError::Tool(
                        hook.id.clone(),
                        "host_rpc hook requires an active host callback (e.g. `decflow serve`)".into(),
                    ));
                };
                cb(hook, ctx)
            }
            HookBackend::DecisionPack {
                pack,
                pass_if_all,
                deny_if_any,
                escalate_if_any,
                escalate_on_uncertain,
            } => {
                let Some(provider) = &self.provider else {
                    return Err(ProviderError::Auth(
                        "decision_pack hook requires a configured provider".into(),
                    ));
                };
                let ppath = self.resolve_path(pack);
                let raw = fs::read_to_string(&ppath).map_err(|e| {
                    ProviderError::Tool(hook.id.clone(), format!("reading hook pack {}: {e}", ppath.display()))
                })?;
                let ext = ppath.extension().and_then(|e| e.to_str()).unwrap_or("toml");
                let cpack: CascadePack = parse_pack(&raw, ext).map_err(|e| {
                    ProviderError::Protocol(format!("invalid hook CascadePack {}: {e}", ppath.display()))
                })?;
                let mut ledger = ProvenanceLedger::new();
                ledger.add_evidence(EvidenceItem::new(
                    "hook_context",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "event": ctx.event,
                        "tool_id": ctx.tool_id,
                        "transport": ctx.transport,
                        "mutating": ctx.mutating,
                        "payload": ctx.payload,
                    }))
                    .unwrap_or_default(),
                ));
                let res = run_cascade(&cpack, &mut ledger, provider.as_ref(), provider.as_ref())?;
                let values: BTreeMap<String, String> = res
                    .outcomes
                    .iter()
                    .map(|(k, v)| (k.clone(), v.final_value.clone()))
                    .collect();
                let mut meta = BTreeMap::new();
                meta.insert("outcomes".into(), serde_json::to_value(&res.outcomes).unwrap_or(Value::Null));
                meta.insert("telemetry".into(), serde_json::to_value(&res.telemetry).unwrap_or(Value::Null));

                if deny_if_any.iter().any(|p| matches_outcome_predicate(p, &values)) {
                    let mut v = HookVerdict::deny(&hook.id, format!("matched deny predicate in {}", cpack.name));
                    v.metadata = meta;
                    return Ok(v);
                }
                if escalate_if_any.iter().any(|p| matches_outcome_predicate(p, &values)) {
                    let mut v = HookVerdict::escalate(&hook.id, format!("matched escalate predicate in {}", cpack.name));
                    v.metadata = meta;
                    return Ok(v);
                }
                if *escalate_on_uncertain && !res.flagged_checks.is_empty() {
                    let mut v = HookVerdict::escalate(
                        &hook.id,
                        format!("uncertain checks in {}: {:?}", cpack.name, res.flagged_checks),
                    );
                    v.metadata = meta;
                    return Ok(v);
                }
                if !pass_if_all.is_empty()
                    && pass_if_all.iter().all(|p| matches_outcome_predicate(p, &values))
                {
                    let mut v = HookVerdict::allow(&hook.id);
                    v.metadata = meta;
                    return Ok(v);
                }
                let mut v = HookVerdict::defer(&hook.id);
                v.metadata = meta;
                Ok(v)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::{HookAction, HookEventKind, HookFailMode, ToolTransport};

    #[test]
    fn command_hook_allows_and_denies_dynamically() {
        let ledger = ProvenanceLedger::new();
        let handler = CompositeHookHandler::new();
        let hook = HookSpec {
            id: "path_policy".into(),
            description: "allow only src/".into(),
            on: vec![HookEventKind::OnPermissionRequest],
            match_tools: vec![],
            match_transports: vec![ToolTransport::Acp],
            only_mutating: false,
            backend: HookBackend::Command {
                cmd: vec![
                    "python3".into(),
                    "-c".into(),
                    "import json,sys; c=json.load(sys.stdin); p=str(c['payload']); print(json.dumps({'action':'allow' if 'src/' in p else 'deny','reason':'path rule'}))".into(),
                ],
                cwd: None,
                timeout_s: Some(5),
            },
            on_error: HookFailMode::Deny,
        };
        let ok_ctx = HookContext::new(
            HookEventKind::OnPermissionRequest,
            Some("acp_agent".into()),
            Some(ToolTransport::Acp),
            false,
            None,
            serde_json::json!({"path": "src/main.rs"}),
            ledger.delegate_envelope("d1", "readonly", &BTreeMap::new()),
        );
        let bad_ctx = HookContext::new(
            HookEventKind::OnPermissionRequest,
            Some("acp_agent".into()),
            Some(ToolTransport::Acp),
            false,
            None,
            serde_json::json!({"path": ".github/workflows/ci.yml"}),
            ledger.delegate_envelope("d1", "readonly", &BTreeMap::new()),
        );
        assert_eq!(handler.invoke(&hook, &ok_ctx).unwrap().action, HookAction::Allow);
        assert_eq!(handler.invoke(&hook, &bad_ctx).unwrap().action, HookAction::Deny);
    }
}
