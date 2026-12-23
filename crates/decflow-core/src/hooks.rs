use crate::ledger::DelegateEnvelope;
use crate::provider::ProviderError;
use crate::spec::ToolTransport;
use crate::telemetry::Telemetry;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Lifecycle event points where user-defined hooks can dynamically inspect,
/// permit, deny, escalate, rewrite, or audit operations across ALL transports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HookEventKind {
    /// Fired before dispatching any tool, coding agent, frontier leaf, or subgraph.
    PreToolCall,
    /// Fired on interactive permission callbacks (e.g. ACP `session/request_permission`,
    /// `fs/write_text_file`) so hosts/packs define permission rules dynamically.
    OnPermissionRequest,
    /// Fired after a tool/agent returns output, before committing evidence to Lane 1.
    /// Can redact/rewrite `evidence` via `modified_payload` or reject untrusted output.
    /// `Deny` withholds the output and the run goes on. `EscalateHuman` withholds it, stops the
    /// run, and keeps the output in the session log for the reviewer.
    PostToolCall,
    /// Fired before honoring `goal_satisfied` / `tool_stop` so packs can require checks.
    PreStop,
    /// Read-only audit/telemetry sink fired after each router step.
    OnStep,
}

/// Fail mode when a hook errors or times out (fail-closed by default!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HookFailMode {
    #[default]
    Deny,
    EscalateHuman,
    /// Go on without the hook. If its `decision_pack` has a mistake in it, deny all the same.
    Defer,
}

/// Closed-set action returned by a hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookAction {
    Allow,
    Deny,
    EscalateHuman,
    /// Pass decision down to the next matching hook in the ordered chain.
    Defer,
}

/// Pluggable backend for a dynamically defined hook.
/// No hardcoded security heuristics live in transports — policies live in config/hooks.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum HookBackend {
    /// Always return `Allow` (e.g. explicit allowlist rule for matching tools).
    Allow {},
    /// Always return `Deny` with an explicit reason.
    Deny {
        #[serde(default)]
        reason: Option<String>,
    },
    /// Always return `EscalateHuman` with an explicit reason.
    EscalateHuman {
        #[serde(default)]
        reason: Option<String>,
    },
    /// Safe `shell=false` command receiving `HookContext` JSON on stdin and returning
    /// `HookVerdict` JSON on stdout (e.g. OPA/Rego wrapper, path allowlist, Python policy).
    Command {
        cmd: Vec<String>,
        #[serde(default)]
        cwd: Option<String>,
        #[serde(default)]
        timeout_s: Option<u64>,
    },
    /// HTTP webhook receiving `HookContext` JSON and returning `HookVerdict` JSON.
    Http {
        url: String,
        #[serde(default)]
        auth_env: Option<String>,
        #[serde(default)]
        timeout_s: Option<u64>,
    },
    /// Bidirectional callback to the host process (e.g. `decflow serve` stdio JSON-RPC
    /// `decflow/hook` method so an IDE or parent coding agent answers dynamically).
    HostRpc {
        #[serde(default)]
        method: Option<String>,
        #[serde(default)]
        timeout_s: Option<u64>,
    },
    /// Optional user-authored `CascadePack` TOML/JSON executed via `gemini-decision-2`
    /// when a domain wants semantic predicate checks — completely user-defined.
    DecisionPack {
        pack: String,
        /// Allow when ALL listed check keys match `"yes"` / `"true"` / `"entailment"` (or `key=value`).
        #[serde(default)]
        pass_if_all: Vec<String>,
        /// Deny when ANY listed check key matches (e.g. `"is_out_of_scope"` or `"cap_exceeded=yes"`).
        #[serde(default)]
        deny_if_any: Vec<String>,
        /// Escalate when ANY listed check key matches (or when any check escalates to frontier).
        #[serde(default)]
        escalate_if_any: Vec<String>,
        #[serde(default = "default_true")]
        escalate_on_uncertain: bool,
    },
}

fn default_true() -> bool {
    true
}

/// Declarative hook definition attachable in `RouterPack.hooks` or standalone `--hooks policy.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HookSpec {
    pub id: String,
    #[serde(default)]
    pub description: String,
    pub on: Vec<HookEventKind>,
    /// Exact tool IDs, prefix globs ending in `*`, or `"*"` (empty = matches all tools).
    #[serde(default)]
    pub match_tools: Vec<String>,
    /// Restrict to specific transports (empty = matches all transports).
    #[serde(default)]
    pub match_transports: Vec<ToolTransport>,
    /// If true, only matches mutating operations.
    #[serde(default)]
    pub only_mutating: bool,
    pub backend: HookBackend,
    #[serde(default)]
    pub on_error: HookFailMode,
}

impl HookSpec {
    pub fn matches(
        &self,
        event: HookEventKind,
        tool_id: Option<&str>,
        transport: Option<&ToolTransport>,
        mutating: bool,
    ) -> bool {
        if !self.on.contains(&event) {
            return false;
        }
        if self.only_mutating && !mutating {
            return false;
        }
        if !self.match_transports.is_empty() {
            match transport {
                Some(t) if self.match_transports.contains(t) => {}
                _ => return false,
            }
        }
        if !self.match_tools.is_empty() {
            let Some(tid) = tool_id else {
                return false;
            };
            let ok = self.match_tools.iter().any(|pat| glob_match(pat, tid));
            if !ok {
                return false;
            }
        }
        true
    }
}

/// Standalone reusable policy pack loadable via `decflow route --hooks policy.toml`
/// or `decflow replay <sid> --hooks policy.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookPolicyPack {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub hooks: Vec<HookSpec>,
}

/// Input envelope sent to every hook backend.
/// Preserves the compile-time Lane-3 quarantine: NO scratchpad/probabilities/trace fields!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookContext {
    pub protocol: String,
    pub event: HookEventKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<ToolTransport>,
    pub mutating: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_id: Option<String>,
    #[serde(default)]
    pub payload: Value,
    pub delegate_envelope: DelegateEnvelope,
}

pub const HOOK_PROTOCOL: &str = "decflow.hook.v1";

impl HookContext {
    pub fn new(
        event: HookEventKind,
        tool_id: Option<String>,
        transport: Option<ToolTransport>,
        mutating: bool,
        execution_id: Option<String>,
        payload: Value,
        delegate_envelope: DelegateEnvelope,
    ) -> Self {
        Self {
            protocol: HOOK_PROTOCOL.to_string(),
            event,
            tool_id,
            transport,
            mutating,
            execution_id,
            payload,
            delegate_envelope,
        }
    }
}

/// Verdict returned by a single hook invocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookVerdict {
    pub action: HookAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub hook_id: String,
    /// Optional rewritten payload (e.g. redacted evidence in `post_tool_call` or filtered args).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_payload: Option<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, Value>,
}

impl HookVerdict {
    pub fn allow(hook_id: impl Into<String>) -> Self {
        Self {
            action: HookAction::Allow,
            reason: None,
            hook_id: hook_id.into(),
            modified_payload: None,
            metadata: BTreeMap::new(),
        }
    }

    pub fn deny(hook_id: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            action: HookAction::Deny,
            reason: Some(reason.into()),
            hook_id: hook_id.into(),
            modified_payload: None,
            metadata: BTreeMap::new(),
        }
    }

    pub fn escalate(hook_id: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            action: HookAction::EscalateHuman,
            reason: Some(reason.into()),
            hook_id: hook_id.into(),
            modified_payload: None,
            metadata: BTreeMap::new(),
        }
    }

    pub fn defer(hook_id: impl Into<String>) -> Self {
        Self {
            action: HookAction::Defer,
            reason: None,
            hook_id: hook_id.into(),
            modified_payload: None,
            metadata: BTreeMap::new(),
        }
    }
}

/// Aggregated result after evaluating an ordered `HookChain`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookDecision {
    pub action: HookAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decided_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_payload: Option<Value>,
    #[serde(default)]
    pub trace: Vec<HookVerdict>,
}

impl HookDecision {
    pub fn is_allowed(&self) -> bool {
        matches!(self.action, HookAction::Allow | HookAction::Defer)
    }

    pub fn is_explicitly_allowed(&self) -> bool {
        self.action == HookAction::Allow
    }

    /// Merge any `metadata["telemetry"]` emitted by hooks (for example `HookBackend::DecisionPack`)
    /// into the caller's running `Telemetry` so cost/latency trade-offs reflect hook spend.
    pub fn merge_telemetry(&self, dst: &mut Telemetry) {
        for v in &self.trace {
            if let Some(raw) = v.metadata.get("telemetry") {
                if let Ok(tel) = serde_json::from_value::<Telemetry>(raw.clone()) {
                    dst.merge(&tel);
                }
            }
        }
    }
}

/// Pure extension point implemented by `CompositeHookHandler` (native), host RPC bridges, or mocks.
pub trait HookHandler: Sync {
    fn invoke(&self, hook: &HookSpec, ctx: &HookContext) -> Result<HookVerdict, ProviderError>;
}

/// Default no-op handler supporting built-in static backends (`Allow`/`Deny`/`EscalateHuman`)
/// when no native process/HTTP handler is attached (useful for WASM & tests).
#[derive(Debug, Default, Clone)]
pub struct StaticHookHandler;

impl HookHandler for StaticHookHandler {
    fn invoke(&self, hook: &HookSpec, _ctx: &HookContext) -> Result<HookVerdict, ProviderError> {
        match &hook.backend {
            HookBackend::Allow {} => Ok(HookVerdict::allow(&hook.id)),
            HookBackend::Deny { reason } => Ok(HookVerdict::deny(
                &hook.id,
                reason.clone().unwrap_or_else(|| "denied by static hook".into()),
            )),
            HookBackend::EscalateHuman { reason } => Ok(HookVerdict::escalate(
                &hook.id,
                reason.clone().unwrap_or_else(|| "escalated by static hook".into()),
            )),
            other => Err(ProviderError::Tool(
                hook.id.clone(),
                format!("hook backend {other:?} requires a native/host HookHandler"),
            )),
        }
    }
}

/// Ordered chain of dynamic lifecycle hooks.
/// Evaluation rules:
/// - Matching hooks run in order.
/// - `Defer` passes control to the next matching hook (carrying any `modified_payload`).
/// - First non-`Defer` verdict (`Allow` / `Deny` / `EscalateHuman`) short-circuits and decides.
/// - If a hook errors/times out, `hook.on_error` applies (default fail-closed `Deny`).
/// - If no hook matches or all `Defer`, returns `HookAction::Defer` so the caller applies
///   its explicit default (`allow` for read-only hooks, `deny` for unapproved mutating permissions).
#[derive(Debug, Default, Clone)]
pub struct HookChain {
    hooks: Vec<HookSpec>,
}

impl HookChain {
    pub fn new(hooks: Vec<HookSpec>) -> Self {
        Self { hooks }
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    pub fn hooks(&self) -> &[HookSpec] {
        &self.hooks
    }

    pub fn extend(&mut self, more: impl IntoIterator<Item = HookSpec>) {
        self.hooks.extend(more);
    }

    pub fn has_matching(
        &self,
        event: HookEventKind,
        tool_id: Option<&str>,
        transport: Option<&ToolTransport>,
        mutating: bool,
    ) -> bool {
        self.hooks
            .iter()
            .any(|h| h.matches(event, tool_id, transport, mutating))
    }

    pub fn evaluate(&self, ctx: &HookContext, handler: &dyn HookHandler) -> HookDecision {
        let mut trace = Vec::new();
        let mut current_ctx = ctx.clone();
        let mut latest_payload: Option<Value> = None;

        for hook in &self.hooks {
            if !hook.matches(
                current_ctx.event,
                current_ctx.tool_id.as_deref(),
                current_ctx.transport.as_ref(),
                current_ctx.mutating,
            ) {
                continue;
            }

            let mut verdict = match handler.invoke(hook, &current_ctx) {
                Ok(v) => v,
                Err(err) => {
                    let msg = format!("hook '{}' error: {err}", hook.id);
                    match hook.on_error {
                        HookFailMode::Deny => HookVerdict::deny(&hook.id, msg),
                        HookFailMode::EscalateHuman => HookVerdict::escalate(&hook.id, msg),
                        HookFailMode::Defer => {
                            let mut v = HookVerdict::defer(&hook.id);
                            v.reason = Some(msg);
                            v
                        }
                    }
                }
            };
            if verdict.hook_id.is_empty() {
                verdict.hook_id = hook.id.clone();
            }
            if let Some(mp) = verdict.modified_payload.clone() {
                current_ctx.payload = mp.clone();
                latest_payload = Some(mp);
            }
            let action = verdict.action;
            let decided_by = verdict.hook_id.clone();
            let reason = verdict.reason.clone();
            trace.push(verdict);

            if action != HookAction::Defer {
                return HookDecision {
                    action,
                    decided_by: Some(decided_by),
                    reason,
                    modified_payload: latest_payload,
                    trace,
                };
            }
        }

        HookDecision {
            action: HookAction::Defer,
            decided_by: None,
            reason: None,
            modified_payload: latest_payload,
            trace,
        }
    }
}

/// Simple glob matcher supporting `*` wildcards (zero regex overhead, WASM-ready).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            let Some(after) = rest.strip_prefix(part) else {
                return false;
            };
            rest = after;
        } else if idx == parts.len() - 1 {
            return rest.ends_with(part);
        } else if let Some(pos) = rest.find(part) {
            rest = &rest[pos + part.len()..];
        } else {
            return false;
        }
    }
    true
}

/// Evaluate a predicate token like `"cap_exceeded"` (matches yes/true/entailment) or `"tier=high"`.
pub fn matches_outcome_predicate(pred: &str, outcomes: &BTreeMap<String, String>) -> bool {
    if let Some((k, expected)) = pred.split_once('=') {
        outcomes
            .get(k.trim())
            .map(|v| v.eq_ignore_ascii_case(expected.trim()))
            .unwrap_or(false)
    } else {
        outcomes
            .get(pred.trim())
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "yes" | "true" | "entailment"))
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::ProvenanceLedger;

    struct FailingHandler;
    impl HookHandler for FailingHandler {
        fn invoke(&self, _hook: &HookSpec, _ctx: &HookContext) -> Result<HookVerdict, ProviderError> {
            Err(ProviderError::Transport("timeout".into()))
        }
    }

    #[test]
    fn hook_chain_fail_closed_and_glob_matching() {
        assert!(glob_match("erp_*", "erp_write"));
        assert!(!glob_match("erp_*", "git_diff"));
        assert!(glob_match("*", "anything"));
        assert!(glob_match("src*rs", "src/main.rs"));

        let ledger = ProvenanceLedger::new();
        let env = ledger.delegate_envelope("doc1", "readonly", &BTreeMap::new());
        let ctx = HookContext::new(
            HookEventKind::PreToolCall,
            Some("erp_write".into()),
            Some(ToolTransport::Mcp),
            true,
            Some("exec_abc".into()),
            serde_json::json!({"amount": 50000}),
            env,
        );

        let chain = HookChain::new(vec![HookSpec {
            id: "broken_policy".into(),
            description: "fails".into(),
            on: vec![HookEventKind::PreToolCall],
            match_tools: vec!["erp_*".into()],
            match_transports: vec![],
            only_mutating: true,
            backend: HookBackend::Http {
                url: "http://127.0.0.1:1".into(),
                auth_env: None,
                timeout_s: Some(1),
            },
            on_error: HookFailMode::Deny,
        }]);
        let dec = chain.evaluate(&ctx, &FailingHandler);
        assert_eq!(dec.action, HookAction::Deny);
        assert_eq!(dec.decided_by.as_deref(), Some("broken_policy"));
        assert!(!dec.is_allowed());
    }

    #[test]
    fn hook_chain_defer_then_allow_and_rewrite_payload() {
        struct RewriteHandler;
        impl HookHandler for RewriteHandler {
            fn invoke(&self, hook: &HookSpec, ctx: &HookContext) -> Result<HookVerdict, ProviderError> {
                if hook.id == "redact" {
                    let mut v = HookVerdict::defer("redact");
                    v.modified_payload = Some(serde_json::json!({"text": "REDACTED"}));
                    Ok(v)
                } else {
                    assert_eq!(ctx.payload["text"], "REDACTED");
                    Ok(HookVerdict::allow(&hook.id))
                }
            }
        }

        let ledger = ProvenanceLedger::new();
        let env = ledger.delegate_envelope("doc1", "readonly", &BTreeMap::new());
        let ctx = HookContext::new(
            HookEventKind::PostToolCall,
            Some("fhir_read".into()),
            Some(ToolTransport::Mcp),
            false,
            None,
            serde_json::json!({"text": "SSN 123-45-6789"}),
            env,
        );
        let chain = HookChain::new(vec![
            HookSpec {
                id: "redact".into(),
                description: "".into(),
                on: vec![HookEventKind::PostToolCall],
                match_tools: vec![],
                match_transports: vec![],
                only_mutating: false,
                backend: HookBackend::Allow {},
                on_error: HookFailMode::Deny,
            },
            HookSpec {
                id: "approve".into(),
                description: "".into(),
                on: vec![HookEventKind::PostToolCall],
                match_tools: vec![],
                match_transports: vec![],
                only_mutating: false,
                backend: HookBackend::Allow {},
                on_error: HookFailMode::Deny,
            },
        ]);
        let dec = chain.evaluate(&ctx, &RewriteHandler);
        assert_eq!(dec.action, HookAction::Allow);
        assert_eq!(dec.modified_payload.unwrap()["text"], "REDACTED");
        assert_eq!(dec.trace.len(), 2);
    }

    #[test]
    fn outcome_predicates_match_expected_forms() {
        let mut m = BTreeMap::new();
        m.insert("safe".into(), "yes".into());
        m.insert("tier".into(), "HIGH".into());
        assert!(matches_outcome_predicate("safe", &m));
        assert!(matches_outcome_predicate("tier=high", &m));
        assert!(!matches_outcome_predicate("tier=low", &m));
    }

    #[test]
    fn hook_decision_merges_metadata_telemetry() {
        let mut t = Telemetry::default();
        t.decision_calls = 1;
        t.decision_input_tokens = 400;
        t.est_usd = 0.00004;
        let mut v = HookVerdict::deny("ipi_guard", "injection");
        v.metadata.insert("telemetry".into(), serde_json::to_value(&t).unwrap());
        let dec = HookDecision {
            action: HookAction::Deny,
            decided_by: Some("ipi_guard".into()),
            reason: Some("injection".into()),
            modified_payload: None,
            trace: vec![v],
        };
        let mut dst = Telemetry::default();
        dec.merge_telemetry(&mut dst);
        assert_eq!(dst.decision_calls, 1);
        assert_eq!(dst.decision_input_tokens, 400);
        assert!((dst.est_usd - 0.00004).abs() < 1e-9);
    }
}
