use crate::cascade::{extract_json_object, run_cascade, UNRESOLVED};
use crate::dag::run_dag;
use crate::engine::run_domain_pack;
use crate::hash::compute_execution_id;
use crate::hooks::{
    HookAction, HookChain, HookContext, HookEventKind, HookHandler, StaticHookHandler,
};
use crate::input::{Media, Input};
use crate::ledger::{DelegateEnvelope, EvidenceItem, EvidenceTrust, ProvenanceLedger, UNABLE_TO_DETERMINE};
use crate::provider::{
    Criteria, DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, ExecutionContext,
    FrontierProvider, FrontierRequest, ProviderError, ToolExecutor, ToolOutput,
};
use crate::registry::{ClosureCascadeLoader, NodeLoader, NodeRef, RuntimeContext};
use crate::search::{Judge, Outlook, Search, SearchSpec};
use crate::session::{SessionEvent, SessionRecorder};
use crate::spec::{AxisSpec, CascadePack, RouterPack, SlotSpec, ToolKind, ToolSpec, ToolTransport};
use crate::telemetry::{ApiUsage, Telemetry};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterStep {
    pub step: usize,
    pub p_goal_done: f64,
    pub chosen_tool: String,
    pub conf: f64,
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wave_tools: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterResult {
    pub pack: String,
    pub tool_path: Vec<String>,
    pub escalated: Vec<String>,
    pub resolved: BTreeMap<String, Value>,
    pub evidence_sources: Vec<String>,
    pub steps: Vec<RouterStep>,
    pub telemetry: Telemetry,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowHookEvent {
    pub seq: u64,
    pub event: String,
    pub tool: String,
    pub action: HookAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decided_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowReplayReport {
    pub pack: String,
    pub total_events: usize,
    pub checked_tool_events: usize,
    pub would_allow: usize,
    pub would_deny: usize,
    pub would_escalate: usize,
    pub decisions: Vec<ShadowHookEvent>,
    pub baseline: RouterResult,
}

/// Offline deterministic replay of a saved `events.jsonl` session log (zero network calls).
pub fn replay_router(pack_name: &str, events: &[SessionEvent]) -> RouterResult {
    let mut tool_path = Vec::new();
    let mut escalated = Vec::new();
    let mut resolved = BTreeMap::new();
    let mut evidence_sources = Vec::new();
    let mut steps = Vec::new();
    let mut telemetry = Telemetry::default();

    for ev in events {
        let text = |key: &str| ev.payload.get(key).and_then(|v| v.as_str());
        let number = |key: &str| ev.payload.get(key).and_then(|v| v.as_f64()).unwrap_or(0.0);
        match ev.kind.as_str() {
            "router_step" => {
                let stop_reason = text("stop_reason").map(str::to_string);
                let step = ev.payload.get("step").and_then(|v| v.as_u64()).unwrap_or(steps.len() as u64) as usize;
                let wave_tools = ev
                    .payload
                    .get("wave_tools")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                if stop_reason.as_deref() == Some("escalate_human") {
                    escalated.push(pack_name.to_string());
                }
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut telemetry, true, u);
                }
                steps.push(RouterStep {
                    step,
                    p_goal_done: number("p_goal_done"),
                    chosen_tool: text("chosen_tool").unwrap_or("").to_string(),
                    conf: number("conf"),
                    stop_reason,
                    wave_tools,
                });
            }
            "tool_completed" => {
                if let Some(tid) = text("tool") {
                    tool_path.push(tid.to_string());
                    telemetry.tool_calls += 1;
                    if ev.payload.get("is_agent").and_then(|v| v.as_bool()).unwrap_or(false) {
                        telemetry.agent_calls += 1;
                    }
                    let withheld = ev.payload.get("withheld").is_some_and(|v| !v.is_null());
                    if let Some(src) = text("source").filter(|_| !withheld) {
                        evidence_sources.push(src.to_string());
                    }
                }
                if let Some(res_obj) = ev.payload.get("resolved").and_then(|v| v.as_object()) {
                    for (k, v) in res_obj {
                        resolved.insert(k.clone(), v.clone());
                    }
                }
            }
            "self_recurse_completed" => {
                escalated.extend(output_escalations(ev));
                if let Some(tid) = text("tool") {
                    tool_path.push(tid.to_string());
                    telemetry.tool_calls += 1;
                    if let Some(sum) = ev.payload.get("summary") {
                        resolved.insert(tid.to_string(), sum.clone());
                    }
                    if let Some(src) = text("source") {
                        evidence_sources.push(src.to_string());
                    }
                }
                if let Some(sub_tel) = ev
                    .payload
                    .get("telemetry")
                    .and_then(|v| serde_json::from_value::<Telemetry>(v.clone()).ok())
                {
                    telemetry.merge(&sub_tel);
                }
            }
            "frontier_completed" => {
                if let Some(tid) = text("tool") {
                    tool_path.push(tid.to_string());
                    telemetry.tool_calls += 1;
                    if let Some(txt) = ev.payload.get("text") {
                        resolved.insert(tid.to_string(), txt.clone());
                    }
                    if let Some(src) = text("source") {
                        evidence_sources.push(src.to_string());
                    }
                }
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut telemetry, false, u);
                }
            }
            "resume_escalated" => {
                let field = |key| text(key).unwrap_or("");
                escalated.push(format!("{}:interrupted({})", field("tool"), field("execution_id")));
            }
            "hook_escalated" => escalated.push(text("tool").unwrap_or(pack_name).to_string()),
            _ => {}
        }
    }

    RouterResult {
        pack: pack_name.to_string(),
        tool_path,
        escalated,
        resolved,
        evidence_sources,
        steps,
        telemetry: telemetry.rounded(),
    }
}

/// Shadow-mode policy replay: evaluate a NEW `HookChain` offline against saved `events.jsonl`
/// records to quantify blocks/escalations before deploying policy changes.
pub fn replay_router_with_hooks(
    pack_name: &str,
    events: &[SessionEvent],
    hooks: &HookChain,
    handler: &dyn HookHandler,
) -> ShadowReplayReport {
    let baseline = replay_router(pack_name, events);
    let mut ledger = ProvenanceLedger::new();
    let mut resolved = BTreeMap::new();
    let mut decisions = Vec::new();
    let mut would_allow = 0usize;
    let mut would_deny = 0usize;
    let mut would_escalate = 0usize;

    for (i, ev) in events.iter().enumerate() {
        match ev.kind.as_str() {
            "tool_completed" => {
                let tool = ev.payload.get("tool").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let transport = ev
                    .payload
                    .get("transport")
                    .and_then(|v| serde_json::from_value(v.clone()).ok());
                let mutating = ev
                    .payload
                    .get("source")
                    .and_then(|v| v.as_str())
                    .map(|s| s.ends_with(":mutating"))
                    .unwrap_or(false);
                let exec_id = ev
                    .payload
                    .get("execution_id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let env = ledger.delegate_envelope(&ev.session_id, if mutating { "mutating" } else { "readonly" }, &resolved);
                let ctx = HookContext::new(
                    HookEventKind::PreToolCall,
                    Some(tool.clone()),
                    transport,
                    mutating,
                    exec_id,
                    ev.payload.clone(),
                    env,
                );
                let dec = hooks.evaluate(&ctx, handler);
                match dec.action {
                    HookAction::Deny => would_deny += 1,
                    HookAction::EscalateHuman => would_escalate += 1,
                    HookAction::Allow | HookAction::Defer => would_allow += 1,
                }
                decisions.push(ShadowHookEvent {
                    seq: ev.seq,
                    event: ev.kind.clone(),
                    tool,
                    action: dec.action,
                    decided_by: dec.decided_by,
                    reason: dec.reason,
                });

                if output_withheld(events, i) {
                    continue;
                }
                if let Some(res_obj) = ev.payload.get("resolved").and_then(|v| v.as_object()) {
                    for (k, v) in res_obj {
                        resolved.insert(k.clone(), v.clone());
                    }
                }
                if let Some(item) = logged_evidence(ev, "replayed") {
                    ledger.add_evidence(item);
                }
            }
            "self_recurse_completed" | "frontier_completed" => {
                if let Some(item) = logged_evidence(ev, "replayed") {
                    ledger.add_evidence(item);
                }
            }
            _ => {}
        }
    }

    ShadowReplayReport {
        pack: pack_name.to_string(),
        total_events: events.len(),
        checked_tool_events: decisions.len(),
        would_allow,
        would_deny,
        would_escalate,
        decisions,
        baseline,
    }
}

/// Rebuild the Lane 1 item a completion event recorded, with the trust it had when logged.
/// Logs written before `trust` was recorded get the least trust the event kind can carry:
/// tool output, and routers that may relay it, are untrusted; other results are model-written.
fn logged_evidence(ev: &SessionEvent, default_source: &str) -> Option<EvidenceItem> {
    let images: Vec<Media> = ev
        .payload
        .get("images")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let text = ev
        .payload
        .get("evidence")
        .or_else(|| ev.payload.get("text"))
        .and_then(|v| v.as_str())
        .or(if images.is_empty() { None } else { Some("") })?;
    let source = ev.payload.get("source").and_then(|v| v.as_str()).unwrap_or(default_source);
    let trust = ev
        .payload
        .get("trust")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or(match ev.kind.as_str() {
            "frontier_completed" => EvidenceTrust::ModelDerived,
            "self_recurse_completed" if !source.starts_with("self_recurse:router:") => EvidenceTrust::ModelDerived,
            _ => EvidenceTrust::ExternalUntrusted,
        });
    Some(EvidenceItem::new(source, text).with_images(images).with_trust(trust))
}

/// Escalations of tool output this event records, as they appear in `RouterResult::escalated`.
/// A `pre_tool_call` escalation is not one: that tool never ran, so resume may ask again.
fn output_escalations(ev: &SessionEvent) -> Vec<String> {
    let text = |k: &str| ev.payload.get(k).and_then(|v| v.as_str());
    let tool = || vec![text("tool").unwrap_or("").to_string()];
    match ev.kind.as_str() {
        "hook_escalated" if text("hook_event") == Some("post_tool_call") => tool(),
        "tool_completed" if text("withheld") == Some("escalated") => tool(),
        "self_recurse_completed" => ev
            .payload
            .get("halted_by")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// True if a hook refused or escalated the output of the `tool_completed` event at `i`.
/// Older logs have no `withheld` field and stored the flagged output right after its escalation.
fn output_withheld(events: &[SessionEvent], i: usize) -> bool {
    let ev = &events[i];
    if ev.kind != "tool_completed" {
        return false;
    }
    ev.payload.get("withheld").is_some_and(|v| !v.is_null())
        || i.checked_sub(1).is_some_and(|p| {
            let prev = &events[p];
            prev.kind == "hook_escalated"
                && !output_escalations(prev).is_empty()
                && prev.payload.get("tool") == ev.payload.get("tool")
        })
}

fn merge_usage_json(tel: &mut Telemetry, is_decision: bool, u: &Value) {
    let in_t = u.get("in_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let out_t = u.get("out_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let th_t = u.get("thought_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let ca_t = u.get("cached_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let cost = u.get("est_usd").and_then(|x| x.as_f64()).unwrap_or(0.0);
    if is_decision {
        tel.decision_calls += 1;
        tel.decision_input_tokens += in_t;
    } else {
        tel.frontier_calls += 1;
        tel.frontier_input_tokens += in_t;
    }
    tel.output_tokens += out_t;
    tel.thought_tokens += th_t;
    tel.cached_tokens += ca_t;
    tel.est_usd += cost;
}

/// Backward-compatible wrapper around `run_router_ctx` (uses pack-embedded hooks + static handler).
#[allow(clippy::too_many_arguments)]
pub fn run_router(
    pack: &RouterPack,
    input_id: &str,
    ledger: &mut ProvenanceLedger,
    decision_provider: &dyn DecisionProvider,
    frontier_provider: &dyn FrontierProvider,
    tool_executor: &dyn ToolExecutor,
    cascade_loader: &dyn Fn(&str) -> Result<CascadePack, ProviderError>,
    recorder: Option<&mut SessionRecorder<'_>>,
) -> Result<RouterResult, ProviderError> {
    run_router_with_resume(
        pack,
        input_id,
        ledger,
        decision_provider,
        frontier_provider,
        tool_executor,
        cascade_loader,
        &[],
        recorder,
    )
}

/// Backward-compatible wrapper with `--resume` fast-forwarding.
#[allow(clippy::too_many_arguments)]
pub fn run_router_with_resume(
    pack: &RouterPack,
    input_id: &str,
    ledger: &mut ProvenanceLedger,
    decision_provider: &dyn DecisionProvider,
    frontier_provider: &dyn FrontierProvider,
    tool_executor: &dyn ToolExecutor,
    cascade_loader: &dyn Fn(&str) -> Result<CascadePack, ProviderError>,
    resume_events: &[SessionEvent],
    recorder: Option<&mut SessionRecorder<'_>>,
) -> Result<RouterResult, ProviderError> {
    let hooks = HookChain::new(pack.hooks.clone());
    let static_handler = StaticHookHandler;
    let loader = ClosureCascadeLoader(cascade_loader);
    let sid = recorder
        .as_ref()
        .map(|r| r.session_id.clone())
        .unwrap_or_else(|| input_id.to_string());
    let mut ctx = RuntimeContext {
        decision: decision_provider,
        frontier: frontier_provider,
        executor: tool_executor,
        hooks: &hooks,
        hook_handler: &static_handler,
        node_loader: &loader,
        recorder,
        session_id: sid,
        depth: 0,
        active_packs: BTreeSet::from([pack.name.clone()]),
    };
    run_router_ctx(pack, input_id, ledger, resume_events, &mut ctx)
}

/// Run a `RouterPack` over `RuntimeContext`.
///
/// Guarantees:
/// - `DelegateEnvelope` never carries Lane 3.
/// - The prompt is prefix-stable (Lane 1 first, changing state last), so Gemini can cache it.
/// - `execution_id = sha256(session, step, tool, args)` is logged in `tool_started` before the
///   tool runs. Resume re-runs an interrupted idempotent tool under the same id and escalates
///   an interrupted non-idempotent one instead of running it again.
pub fn run_router_ctx(
    pack: &RouterPack,
    input_id: &str,
    ledger: &mut ProvenanceLedger,
    resume_events: &[SessionEvent],
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<RouterResult, ProviderError> {
    run_router_tracked(pack, input_id, ledger, resume_events, ctx).map(|run| run.result)
}

/// A router result plus what a parent router must know about it.
struct TrackedRun {
    result: RouterResult,
    /// Least trusted source of any value in `result.resolved`.
    resolved_trust: EvidenceTrust,
    /// The run stopped because a hook sent tool output to a human.
    halted: bool,
}

fn run_router_tracked(
    pack: &RouterPack,
    input_id: &str,
    ledger: &mut ProvenanceLedger,
    resume_events: &[SessionEvent],
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<TrackedRun, ProviderError> {
    pack.validate().map_err(|e| ProviderError::Protocol(format!("router '{}' {e}", pack.name)))?;
    let mut st = RunState {
        remaining_budget: pack.budget,
        given: ledger.evidence().len(),
        ..Default::default()
    };
    if pack.search.is_some() {
        st.search_spec = pack.search.clone();
        st.search = Some(Search::new(pack).map_err(ProviderError::Protocol)?);
    }
    let mut steps: Vec<RouterStep> = Vec::new();

    // Fast-forward durable events on --resume (never re-runs completed tools).
    for (i, ev) in resume_events.iter().enumerate() {
        let escalations = output_escalations(ev);
        if !escalations.is_empty() {
            st.halted = true;
            for e in escalations {
                if !st.escalated.contains(&e) {
                    st.escalated.push(e);
                }
            }
        }
        let withheld = output_withheld(resume_events, i);
        match ev.kind.as_str() {
            "router_step" => {
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut st.telemetry, true, u);
                }
                let p_done = ev.payload.get("p_goal_done").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let chosen = ev.payload.get("chosen_tool").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let conf = ev.payload.get("conf").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let stop_reason = ev.payload.get("stop_reason").and_then(|v| v.as_str()).map(|s| s.to_string());
                let step = ev.payload.get("step").and_then(|v| v.as_u64()).unwrap_or(steps.len() as u64) as usize;
                let wave_tools = ev
                    .payload
                    .get("wave_tools")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                steps.push(RouterStep {
                    step,
                    p_goal_done: p_done,
                    chosen_tool: chosen,
                    conf,
                    stop_reason,
                    wave_tools,
                });
            }
            "tool_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    if let (Some(s), Some(worked)) = (&mut st.search, ev.payload.get("worked").and_then(|v| v.as_bool())) {
                        s.record(tid, worked);
                    }
                    st.goal_reached = ev.payload.get("goal_reached") == Some(&Value::Bool(true));
                    st.visited.insert(tid.to_string());
                    st.history.push(tid.to_string());
                    if let Some(t) = pack.tools.iter().find(|x| x.id == tid) {
                        st.remaining_budget -= t.cost;
                    }
                    st.telemetry.tool_calls += 1;
                    if ev.payload.get("is_agent").and_then(|v| v.as_bool()).unwrap_or(false) {
                        st.telemetry.agent_calls += 1;
                    }
                    if !withheld {
                        let item_opt = logged_evidence(ev, tid);
                        let trust = item_opt
                            .as_ref()
                            .map(|i| i.trust)
                            .unwrap_or(EvidenceTrust::ExternalUntrusted);
                        if let Some(res_obj) = ev.payload.get("resolved").and_then(|v| v.as_object()) {
                            for (k, v) in res_obj {
                                st.resolved.insert(k.clone(), v.clone());
                            }
                            if !res_obj.is_empty() {
                                st.resolved_trust = st.resolved_trust.max(trust);
                            }
                        }
                        if let Some(item) = item_opt {
                            ledger.add_evidence(item.with_hint(tid));
                        }
                    }
                }
            }
            "hook_denied" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    st.blocked_tools.insert(tid.to_string());
                }
            }
            "self_recurse_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    st.visited.insert(tid.to_string());
                    st.history.push(tid.to_string());
                    if let Some(t) = pack.tools.iter().find(|x| x.id == tid) {
                        st.remaining_budget -= t.cost;
                    }
                    st.telemetry.tool_calls += 1;
                    let item_opt = logged_evidence(ev, tid);
                    let trust = item_opt
                        .as_ref()
                        .map(|i| i.trust)
                        .unwrap_or(EvidenceTrust::ModelDerived);
                    if let Some(sum) = ev.payload.get("summary") {
                        st.resolved.insert(tid.to_string(), sum.clone());
                        st.resolved_trust = st.resolved_trust.max(trust);
                    }
                    if let Some(item) = item_opt {
                        ledger.add_evidence(item.with_hint(tid));
                    }
                    if let Some(sub_tel) = ev
                        .payload
                        .get("telemetry")
                        .and_then(|v| serde_json::from_value::<Telemetry>(v.clone()).ok())
                    {
                        st.telemetry.merge(&sub_tel);
                    }
                }
            }
            "search_expanded" => {
                if let (Some(s), Some(o)) = (&mut st.search, ev.payload.get("outlook")) {
                    s.expand(serde_json::from_value(o.clone()).unwrap_or_default());
                }
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut st.telemetry, false, u);
                }
            }
            "frontier_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    st.visited.insert(tid.to_string());
                    st.history.push(tid.to_string());
                    if let Some(t) = pack.tools.iter().find(|x| x.id == tid) {
                        st.remaining_budget -= t.cost;
                    }
                    st.telemetry.tool_calls += 1;
                    if let Some(txt) = ev.payload.get("text").and_then(|v| v.as_str()) {
                        st.resolved.insert(tid.to_string(), Value::String(txt.to_string()));
                        st.resolved_trust = st.resolved_trust.max(EvidenceTrust::ModelDerived);
                    }
                    if let Some(item) = logged_evidence(ev, tid) {
                        ledger.add_evidence(item.with_hint(tid));
                    }
                    if let Some(u) = ev.payload.get("usage") {
                        merge_usage_json(&mut st.telemetry, false, u);
                    }
                }
            }
            _ => {}
        }
    }

    // Output waiting for a human stops the resumed run too.
    let flow = if st.halted {
        Flow::Stop
    } else {
        finish_interrupted_calls(pack, input_id, resume_events, ledger, &mut st, ctx)?
    };

    let start_step = if flow == Flow::Stop { pack.max_steps } else { steps.len() };
    for step in start_step..pack.max_steps {
        let legal: Vec<&ToolSpec> = pack
            .tools
            .iter()
            .filter(|t| t.repeatable || !st.visited.contains(&t.id))
            .filter(|t| !st.blocked_tools.contains(&t.id))
            .filter(|t| t.cost <= st.remaining_budget)
            .filter(|t| pack.allow_mutating || !t.mutating)
            .filter(|t| st.history.len() >= t.min_prior_tools)
            .filter(|t| t.requires_tools.iter().all(|r| st.visited.contains(r)))
            .collect();

        if legal.is_empty() {
            let ev = json!({"node": "ToolRouter", "step": step, "stop_reason": "no_legal_tools"});
            ledger.log(ev.clone());
            let _ = record(ctx, ledger, "router_stop", ev);
            break;
        }

        if let Some(spec) = &pack.search {
            let (done, flow) = search_step(pack, spec, input_id, step, &legal, ledger, &mut st, ctx)?;
            steps.push(done);
            if flow == Flow::Stop {
                break;
            }
            continue;
        }

        let mut criteria = Criteria::new();
        for t in &legal {
            criteria.insert(
                t.id.clone(),
                format!("[{:?}/{:?}, cost={}] {}", t.kind, t.transport, t.cost, t.description),
            );
        }
        criteria.entry("stop".to_string()).or_insert_with(|| {
            "Sufficient grounded evidence is already in LANE 1/LANE 2 to complete the goal; \
             no further tool or agent call is needed."
                .to_string()
        });
        criteria.entry("escalate_human".to_string()).or_insert_with(|| {
            "Cannot safely proceed with available automated tools (ambiguous, conflicting, \
             or high-risk); hand off to a human reviewer."
                .to_string()
        });

        let recent = pack.evidence_window.map_or(0, |n| st.history.len().saturating_sub(n));
        let hist_str = if st.history[recent..].is_empty() {
            "(none)".to_string()
        } else {
            st.history[recent..].join(", ")
        };

        // Single-prefill coalesced batch: __goal_done__ + __next_tool__ + closed-set parameter slots.
        let mut questions = BTreeMap::new();
        questions.insert(
            "__goal_done__".to_string(),
            DecisionQuestion::Noul {
                instructions: format!(
                    "GOAL: {}\nBased STRICTLY on evidence already in LANE 1 and LANE 2 (do NOT \
                     assume unread facts), is the GOAL already fully answered with finalized evidence?",
                    pack.goal
                ),
            },
        );
        questions.insert(
            "__next_tool__".to_string(),
            DecisionQuestion::Choice {
                instructions: format!(
                    "GOAL: {}\nChoose the SINGLE best next tool/action from the available menu \
                     (prefer lower cost when equally informative). Already executed: {hist_str}.",
                    pack.goal
                ),
                criteria,
            },
        );
        for t in &legal {
            for (sname, slot) in &t.slots {
                let qk = format!("{}__slot__{sname}", t.id);
                let q = match slot {
                    SlotSpec::Enum { instructions, values } => DecisionQuestion::Choice {
                        instructions: format!("[Tool {} arg `{sname}`] {instructions}", t.id),
                        criteria: values.clone().into_iter().collect(),
                    },
                    SlotSpec::Bool { instructions, .. } => DecisionQuestion::Noul {
                        instructions: format!("[Tool {} arg `{sname}`] {instructions}", t.id),
                    },
                    SlotSpec::Score { instructions } => DecisionQuestion::Score {
                        instructions: format!("[Tool {} arg `{sname}`] {instructions}", t.id),
                    },
                };
                questions.insert(qk, q);
            }
        }

        // Prefix-stable prompt: immutable Lane 1/Lane 2 first, tiny dynamic router tail last.
        let mut stable_input = render_recent(pack, ledger, &st);
        stable_input.push_text(&format!("\n\nROUTER_GOAL: {}\nROUTER_EXECUTED: {hist_str}", pack.goal));
        let res = ctx.decision.decide(&DecisionRequest {
            model: pack.decision_model.clone(),
            input: stable_input,
            questions,
        })?;
        let cost = st.telemetry.record_decision(&pack.decision_model, &res.usage);

        let p_done = res
            .answers
            .get("__goal_done__")
            .map(|a| a.as_noul())
            .unwrap_or(0.0);
        let (chosen_id, conf, probs) = match res.answers.get("__next_tool__") {
            Some(DecisionAnswer::Choice {
                choice,
                confidence,
                probabilities,
            }) => (choice.clone(), *confidence, probabilities.clone()),
            _ => ("escalate_human".to_string(), 0.0, BTreeMap::new()),
        };

        let mut stop_reason = if p_done >= pack.th_stop {
            Some("goal_satisfied".to_string())
        } else if chosen_id == "stop" {
            Some("tool_stop".to_string())
        } else if chosen_id == "escalate_human" {
            st.escalated.push(pack.name.clone());
            Some("escalate_human".to_string())
        } else {
            None
        };

        // `pre_stop` hook: lets domain packs block premature stopping until mandatory checks run.
        if matches!(stop_reason.as_deref(), Some("goal_satisfied") | Some("tool_stop"))
            && ctx.hooks.has_matching(HookEventKind::PreStop, None, None, false)
        {
            match pre_stop_action(input_id, stop_reason.as_deref(), p_done, ledger, &mut st, ctx) {
                HookAction::Deny => {
                    stop_reason = None;
                    if chosen_id == "stop" || !legal.iter().any(|t| t.id == chosen_id) {
                        // Pick highest-probability non-stop legal tool if available.
                        let alt = legal
                            .iter()
                            .filter(|t| !matches!(t.kind, ToolKind::Stop | ToolKind::EscalateHuman))
                            .max_by(|a, b| {
                                let pa = probs.get(&a.id).copied().unwrap_or(0.0);
                                let pb = probs.get(&b.id).copied().unwrap_or(0.0);
                                pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
                            });
                        if let Some(t) = alt {
                            let tid = t.id.clone();
                            let event = json!({"node": "ToolRouter", "step": step, "p_goal_done": round3(p_done), "chosen_tool": tid, "conf": round3(conf), "probs": probs, "stop_reason": Value::Null, "usage": cost, "pre_stop_override": true});
                            ledger.log(event.clone());
                            let _ = record(ctx, ledger, "router_step", event);
                            steps.push(RouterStep {
                                step,
                                p_goal_done: round3(p_done),
                                chosen_tool: tid.clone(),
                                conf: round3(conf),
                                stop_reason: None,
                                wave_tools: vec![tid.clone()],
                            });
                            let calls = vec![ToolCall::new(&ctx.session_id, step, t, &res.answers)];
                            if dispatch_tools(pack, input_id, step, calls, ledger, &mut st, ctx)? == Flow::Stop {
                                break;
                            }
                            continue;
                        }
                    }
                }
                HookAction::EscalateHuman => {
                    st.escalated.push(pack.name.clone());
                    stop_reason = Some("escalate_human".to_string());
                }
                HookAction::Allow | HookAction::Defer => {}
            }
        }

        // Optional speculative parallel read-only VoI wave.
        let mut selected: Vec<&ToolSpec> = Vec::new();
        if stop_reason.is_none() {
            if let Some(primary) = legal.iter().copied().find(|t| t.id == chosen_id) {
                selected.push(primary);
                if pack.parallel_wave
                    && matches!(primary.kind, ToolKind::Tool | ToolKind::CodingAgent)
                    && primary.idempotent
                    && !primary.mutating
                    && pack.max_wave_size > 1
                {
                    let mut budget_left = st.remaining_budget - primary.cost;
                    let mut extras: Vec<(&ToolSpec, f64)> = legal
                        .iter()
                        .copied()
                        .filter(|t| t.id != primary.id)
                        .filter(|t| matches!(t.kind, ToolKind::Tool | ToolKind::CodingAgent))
                        .filter(|t| t.idempotent && !t.mutating)
                        .filter_map(|t| {
                            let p = probs.get(&t.id).copied().unwrap_or(0.0);
                            if p >= pack.wave_min_prob && t.cost <= budget_left {
                                let voi = p / t.cost.max(0.01);
                                Some((t, voi))
                            } else {
                                None
                            }
                        })
                        .collect();
                    extras.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    for (t, _) in extras {
                        if selected.len() >= pack.max_wave_size {
                            break;
                        }
                        if t.cost <= budget_left {
                            budget_left -= t.cost;
                            selected.push(t);
                        }
                    }
                }
            }
        }

        let wave_ids: Vec<String> = selected.iter().map(|t| t.id.clone()).collect();
        let event = json!({
            "node": "ToolRouter",
            "step": step,
            "p_goal_done": round3(p_done),
            "chosen_tool": chosen_id,
            "conf": round3(conf),
            "probs": probs,
            "stop_reason": stop_reason,
            "wave_tools": wave_ids,
            "usage": cost,
        });
        ledger.log(event.clone());
        let _ = record(ctx, ledger, "router_step", event);

        // `on_step` read-only audit sink.
        if ctx.hooks.has_matching(HookEventKind::OnStep, None, None, false) {
            let env = ledger.delegate_envelope(input_id, "readonly", &st.resolved);
            let hctx = HookContext::new(
                HookEventKind::OnStep,
                Some(chosen_id.clone()),
                None,
                false,
                None,
                json!({"step": step, "p_goal_done": p_done, "wave_tools": wave_ids, "stop_reason": stop_reason}),
                env,
            );
            let hdec = ctx.hooks.evaluate(&hctx, ctx.hook_handler);
            hdec.merge_telemetry(&mut st.telemetry);
        }

        steps.push(RouterStep {
            step,
            p_goal_done: round3(p_done),
            chosen_tool: chosen_id.clone(),
            conf: round3(conf),
            stop_reason: stop_reason.clone(),
            wave_tools: wave_ids,
        });

        if stop_reason.is_some() || selected.is_empty() {
            break;
        }

        let calls = selected
            .into_iter()
            .map(|t| ToolCall::new(&ctx.session_id, step, t, &res.answers))
            .collect();
        if dispatch_tools(pack, input_id, step, calls, ledger, &mut st, ctx)? == Flow::Stop {
            break;
        }
    }

    let evidence_sources = ledger.evidence().iter().map(|e| e.source.clone()).collect();
    Ok(TrackedRun {
        resolved_trust: st.resolved_trust,
        halted: st.halted,
        result: RouterResult {
            pack: pack.name.clone(),
            tool_path: st.history,
            escalated: st.escalated,
            resolved: st.resolved,
            evidence_sources,
            steps,
            telemetry: st.telemetry.rounded(),
        },
    })
}

/// The evidence for one decision. With `evidence_window`, only the newest results. What the run was
/// given counts as one result, however many files it has.
fn render_recent(pack: &RouterPack, ledger: &ProvenanceLedger, st: &RunState) -> crate::input::Input {
    let results = ledger.evidence().len().saturating_sub(st.given);
    ledger.render_from(match pack.evidence_window {
        Some(n) if results >= n => st.given + results - n,
        _ => 0,
    })
}

/// What the `pre_stop` hooks say about ending the run here.
fn pre_stop_action(
    input_id: &str,
    stop_reason: Option<&str>,
    p_done: f64,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> HookAction {
    if !ctx.hooks.has_matching(HookEventKind::PreStop, None, None, false) {
        return HookAction::Allow;
    }
    let env = ledger.delegate_envelope(input_id, "readonly", &st.resolved);
    let payload = json!({"stop_reason": stop_reason, "executed": st.history, "p_goal_done": p_done});
    let hctx = HookContext::new(HookEventKind::PreStop, None, None, false, None, payload, env);
    let hdec = ctx.hooks.evaluate(&hctx, ctx.hook_handler);
    hdec.merge_telemetry(&mut st.telemetry);
    if hdec.action != HookAction::Deny {
        return hdec.action;
    }
    let ev = json!({"hook_event": "pre_stop", "action": "deny", "decided_by": hdec.decided_by, "reason": hdec.reason});
    ledger.log(ev.clone());
    let _ = record(ctx, ledger, "hook_denied", ev);
    HookAction::Deny
}

/// The stop reason once the goal looks reached, or `None` if a `pre_stop` hook refuses.
fn stop_at_goal(
    pack: &RouterPack,
    input_id: &str,
    p_done: f64,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Option<&'static str> {
    match pre_stop_action(input_id, Some("goal_satisfied"), p_done, ledger, st, ctx) {
        HookAction::Deny => None,
        HookAction::EscalateHuman => {
            st.escalated.push(pack.name.clone());
            Some("escalate_human")
        }
        HookAction::Allow | HookAction::Defer => Some("goal_satisfied"),
    }
}

/// One step of a `[search]` pack: judge the state if it is new, then run the tool that
/// `Search::next` picks. Going back over known ground asks no model.
#[allow(clippy::too_many_arguments)]
fn search_step(
    pack: &RouterPack,
    spec: &SearchSpec,
    input_id: &str,
    step: usize,
    legal: &[&ToolSpec],
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<(RouterStep, Flow), ProviderError> {
    let mut p_done = 0.0;
    let mut usage = Value::Null;
    let mut end = None;
    if st.goal_reached {
        p_done = 1.0;
        end = stop_at_goal(pack, input_id, p_done, ledger, st, ctx);
    }
    if end.is_none() && st.search.as_ref().is_some_and(Search::is_new_state) {
        let mut judged = judge_state(pack, legal, ledger, st, ctx)?;
        usage = judged.usage.take();
        if !st.goal_reached {
            p_done = judged.p_done;
            if p_done >= pack.th_stop {
                end = stop_at_goal(pack, input_id, p_done, ledger, st, ctx);
            }
        }
        if end.is_none() {
            let (frontier_usage, reply) = ask_frontier(pack, spec, legal, &mut judged, ledger, st, ctx)?;
            let ev = json!({"step": step, "outlook": judged.outlook, "judged_by": spec, "usage": frontier_usage, "reply": reply});
            if let Some(s) = &mut st.search {
                s.expand(judged.outlook);
            }
            ledger.log(ev.clone());
            let _ = record(ctx, ledger, "search_expanded", ev);
        }
    }
    let allowed = |id: &str| legal.iter().any(|t| t.id == id);
    let next = st.search.as_ref().and_then(|s| s.next(&allowed));
    let stop_reason = if end.is_some() {
        end
    } else if next.is_none() {
        Some("nothing_left_to_try")
    } else {
        None
    };
    let chosen = next.filter(|_| stop_reason.is_none());
    let done = RouterStep {
        step,
        p_goal_done: round3(p_done),
        chosen_tool: chosen.clone().unwrap_or_else(|| "stop".into()),
        conf: 0.0,
        stop_reason: stop_reason.map(str::to_string),
        wave_tools: chosen.iter().cloned().collect(),
    };
    let mut ev = json!({
        "node": "ToolRouterSearch",
        "step": step,
        "p_goal_done": done.p_goal_done,
        "chosen_tool": done.chosen_tool,
        "conf": 0.0,
        "stop_reason": done.stop_reason,
        "wave_tools": done.wave_tools,
    });
    if !usage.is_null() {
        ev["usage"] = usage;
    }
    ledger.log(ev.clone());
    let _ = record(ctx, ledger, "router_step", ev);
    let Some(tool) = chosen.and_then(|id| legal.iter().find(|t| t.id == id)) else {
        return Ok((done, Flow::Stop));
    };
    let calls = vec![ToolCall::new(&ctx.session_id, step, tool, &BTreeMap::new())];
    let flow = dispatch_tools(pack, input_id, step, calls, ledger, st, ctx)?;
    Ok((done, flow))
}

struct Judged {
    p_done: f64,
    outlook: BTreeMap<String, Outlook>,
    usage: Value,
}

fn works_if(t: &ToolSpec) -> String {
    t.works_if.clone().unwrap_or_else(|| format!("Would `{}` ({}) work in the current state?", t.id, t.description))
}

fn direction(pack: &RouterPack) -> String {
    format!("GOAL: {}\nChoose the SINGLE best next tool.", pack.goal)
}

/// Ask the decision model about a state seen for the first time, all in one call.
fn judge_state(
    pack: &RouterPack,
    legal: &[&ToolSpec],
    ledger: &ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<Judged, ProviderError> {
    let mut questions = BTreeMap::from([
        (
            "__goal_done__".to_string(),
            DecisionQuestion::Noul {
                instructions: format!("GOAL: {}\nDoes the evidence show that the GOAL is already reached?", pack.goal),
            },
        ),
        (
            "__next_tool__".to_string(),
            DecisionQuestion::Choice {
                instructions: direction(pack),
                criteria: legal.iter().map(|t| (t.id.clone(), t.description.clone())).collect(),
            },
        ),
    ]);
    for t in legal {
        questions.insert(format!("{}__works", t.id), DecisionQuestion::Noul { instructions: works_if(t) });
    }
    let res = ctx.decision.decide(&DecisionRequest {
        model: pack.decision_model.clone(),
        input: render_recent(pack, ledger, st),
        questions,
    })?;
    let usage = json!(st.telemetry.record_decision(&pack.decision_model, &res.usage));
    let noul = |k: &str| res.answers.get(k).map_or(0.0, |a| a.as_noul());
    let best = |id: &str| match res.answers.get("__next_tool__") {
        Some(DecisionAnswer::Choice { probabilities, choice, .. }) => {
            probabilities.get(id).copied().unwrap_or(if choice == id { 1.0 } else { 0.0 })
        }
        _ => 0.0,
    };
    Ok(Judged {
        p_done: noul("__goal_done__"),
        outlook: legal
            .iter()
            .map(|t| (t.id.clone(), Outlook { works: noul(&format!("{}__works", t.id)), best: best(&t.id) }))
            .collect(),
        usage,
    })
}

/// Where the pack names the frontier model as judge, let its answers replace the decision
/// model's. A question it does not answer keeps the answer it had. Returns usage and reply.
fn ask_frontier(
    pack: &RouterPack,
    spec: &SearchSpec,
    legal: &[&ToolSpec],
    judged: &mut Judged,
    ledger: &ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<(Value, Option<String>), ProviderError> {
    let (ask_works, ask_direction) = (spec.works == Judge::Frontier, spec.direction == Judge::Frontier);
    if !(ask_works || ask_direction) {
        return Ok((Value::Null, None));
    }
    let mut lines = Vec::new();
    if ask_works {
        lines.extend(legal.iter().map(|t| format!("{}: true or false. {}", json!(t.id), works_if(t))));
    }
    if ask_direction {
        let menu: Vec<String> = legal.iter().map(|t| format!("{} ({})", json!(t.id), t.description)).collect();
        lines.push(format!("\"next_tool\": one of {}. {}", menu.join(", "), direction(pack)));
    }
    let mut prompt = render_recent(pack, ledger, st);
    prompt.push_text(&format!("\n\nAnswer from the evidence above, with ONLY a JSON object holding these keys:\n{}", lines.join("\n")));
    let reply = ctx.frontier.generate(&FrontierRequest {
        model: pack.frontier_model.clone(),
        input: prompt,
        thinking_level: Some("low".into()),
        provider: pack.frontier_provider.clone(),
        base_url: pack.frontier_url.clone(),
        auth_env: pack.frontier_auth_env.clone(),
    })?;
    let usage = json!(st.telemetry.record_frontier(&pack.frontier_model, &reply.usage));
    let answers = extract_json_object(&reply.text).unwrap_or_default();
    let next = answers.get("next_tool").and_then(|v| v.as_str()).filter(|n| judged.outlook.contains_key(*n));
    for (id, o) in &mut judged.outlook {
        if let (true, Some(works)) = (ask_works, answers.get(id).and_then(|v| v.as_bool())) {
            o.works = if works { 1.0 } else { 0.0 };
        }
        if let (true, Some(next)) = (ask_direction, next) {
            o.best = if next == id { 1.0 } else { 0.0 };
        }
    }
    Ok((usage, Some(reply.text)))
}

fn extract_slots(tool: &ToolSpec, answers: &BTreeMap<String, DecisionAnswer>) -> BTreeMap<String, Value> {
    let mut args = BTreeMap::new();
    for (sname, slot) in &tool.slots {
        let qk = format!("{}__slot__{sname}", tool.id);
        let Some(ans) = answers.get(&qk) else {
            continue;
        };
        let val = match (slot, ans) {
            (SlotSpec::Enum { .. }, DecisionAnswer::Choice { choice, .. }) => Value::String(choice.clone()),
            (SlotSpec::Bool { threshold, .. }, DecisionAnswer::Noul { noul, .. }) => Value::Bool(*noul >= *threshold),
            (SlotSpec::Score { .. }, DecisionAnswer::Score { score, .. }) => json!(round3(*score)),
            _ => continue,
        };
        args.insert(sname.clone(), val);
    }
    args
}

struct PreconditionOutcome {
    missing: Vec<String>,
    scores: BTreeMap<String, f64>,
    min_score: Option<f64>,
}

/// Stage-2 precondition verification gate: checks every declared required input and
/// optional exact-fit/cardinality predicate against LANE 1/LANE 2 in ONE batched call
/// so intent-matching priors never fabricate missing arguments.
fn verify_tool_preconditions(
    pack: &RouterPack,
    tool: &ToolSpec,
    ledger: &ProvenanceLedger,
    telemetry: &mut Telemetry,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<PreconditionOutcome, ProviderError> {
    let th = tool.precondition_threshold.unwrap_or(pack.precondition_threshold);
    let mut questions = BTreeMap::new();
    for req in &tool.required_inputs {
        let inst = req.check_instructions.clone().unwrap_or_else(|| {
            format!(
                "For tool `{}` ({}), is the REQUIRED parameter `{}` ({}) EXPLICITLY supplied \
                 with concrete value(s) in LANE 1 or LANE 2 — without guessing, inventing, or assuming defaults?",
                tool.id, tool.description, req.name, req.description
            )
        });
        questions.insert(format!("req__{}", req.name), DecisionQuestion::Noul { instructions: inst });
    }
    if tool.verify_exact_fit {
        questions.insert(
            "exact_fit".to_string(),
            DecisionQuestion::Noul {
                instructions: format!(
                    "Does a SINGLE call to `{}` ({}) strictly satisfy the user's request domain, \
                     action, and cardinality (for example, NOT requesting multiple entities when \
                     this tool accepts only one, and NOT missing an unsupported filter)?",
                    tool.id, tool.description
                ),
            },
        );
    }
    if questions.is_empty() {
        return Ok(PreconditionOutcome { missing: Vec::new(), scores: BTreeMap::new(), min_score: None });
    }
    let mut input = ledger.render_input();
    input.push_text(&format!("\n\nCANDIDATE_TOOL: {}\nROUTER_GOAL: {}", tool.id, pack.goal));
    let res = ctx.decision.decide(&DecisionRequest {
        model: pack.decision_model.clone(),
        input,
        questions,
    })?;
    telemetry.record_decision(&pack.decision_model, &res.usage);

    let mut missing = Vec::new();
    let mut scores = BTreeMap::new();
    let mut min_score: Option<f64> = None;
    for req in &tool.required_inputs {
        let p = res
            .answers
            .get(&format!("req__{}", req.name))
            .map(|a| a.as_noul())
            .unwrap_or(0.0);
        scores.insert(req.name.clone(), round3(p));
        min_score = Some(min_score.map_or(p, |m| m.min(p)));
        if p < th {
            missing.push(req.name.clone());
        }
    }
    if tool.verify_exact_fit {
        let p_fit = res.answers.get("exact_fit").map(|a| a.as_noul()).unwrap_or(0.0);
        scores.insert("exact_fit".to_string(), round3(p_fit));
        min_score = Some(min_score.map_or(p_fit, |m| m.min(p_fit)));
        if p_fit < th {
            missing.push("exact_fit".to_string());
        }
    }
    Ok(PreconditionOutcome { missing, scores, min_score })
}

/// Let the large model write the arguments of a tool, and check them against its schema.
/// The inner error says what is missing or wrong. `request.input` holds the goal and the evidence.
#[allow(clippy::type_complexity)]
pub fn fill_args(
    description: &str,
    schema: &Value,
    mut request: FrontierRequest,
    frontier: &dyn FrontierProvider,
) -> Result<(Result<BTreeMap<String, Value>, String>, ApiUsage), ProviderError> {
    request.input.push_text(&format!(
        "\n\nWrite the arguments for one call of this tool, as the next step towards the goal.\nTOOL: {description}\nSCHEMA: {schema}\n\
         Reply with ONLY a JSON object. Take names, numbers and links from the goal and the evidence, never invent them. \
         Leave out optional arguments that are not needed. If a required one is not known, reply {{\"UNKNOWN\": \"its name\"}}."
    ));
    let reply = frontier.generate(&request)?;
    let args: BTreeMap<String, Value> = match extract_json_object(&reply.text) {
        Some(o) => o.into_iter().collect(),
        None => return Ok((Err("arguments that are JSON".into()), reply.usage)),
    };
    Ok((check_args(schema, &args).map(|()| args), reply.usage))
}

fn check_args(schema: &Value, args: &BTreeMap<String, Value>) -> Result<(), String> {
    if let Some(name) = args.get("UNKNOWN") {
        return Err(name.as_str().unwrap_or("an argument").to_string());
    }
    let required = schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str);
    if let Some(name) = required.into_iter().find(|r| !args.contains_key(*r)) {
        return Err(name.to_string());
    }
    for (name, value) in args {
        let spec = &schema["properties"][name];
        let fits = match spec["type"].as_str() {
            Some("string") => value.is_string(),
            Some("integer") => value.is_i64() || value.is_u64(),
            Some("number") => value.is_number(),
            Some("boolean") => value.is_boolean(),
            Some("array") => value.is_array(),
            Some("object") => value.is_object(),
            _ => !spec.is_null(),
        };
        if !fits || spec["enum"].as_array().is_some_and(|e| !e.contains(value)) {
            return Err(format!("a valid {name}"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_tool_output(
    tool: &ToolSpec,
    env: &DelegateEnvelope,
    exec_id: &str,
    args: &BTreeMap<String, Value>,
    out: crate::provider::ToolOutput,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Flow {
    if let Some(k) = st.search_spec.as_ref().and_then(|s| s.done_key.as_ref()) {
        st.goal_reached = out.resolved.get(k) == Some(&Value::Bool(true));
    }
    let worked = st.search_spec.as_ref().map(|s| out.resolved.get(&s.worked_key) != Some(&Value::Bool(false)));
    let mut withheld: Option<&str> = None;
    let mut evidence_opt = out.evidence;
    let mut out_resolved = out.resolved;
    let mut images = out.images;
    let is_agent = tool.kind == ToolKind::CodingAgent;
    let src = format!(
        "{}:{}",
        tool.id,
        if tool.mutating { "mutating" } else { "readonly" }
    );

    if ctx.hooks.has_matching(
        HookEventKind::PostToolCall,
        Some(&tool.id),
        Some(&tool.transport),
        tool.mutating,
    ) {
        let mut payload = json!({"evidence": evidence_opt, "resolved": out_resolved, "args": args});
        if !images.is_empty() {
            payload["images"] = json!(images);
        }
        let hctx = HookContext::new(
            HookEventKind::PostToolCall,
            Some(tool.id.clone()),
            Some(tool.transport.clone()),
            tool.mutating,
            Some(exec_id.to_string()),
            payload,
            env.clone(),
        );
        let hdec = ctx.hooks.evaluate(&hctx, ctx.hook_handler);
        hdec.merge_telemetry(&mut st.telemetry);
        match hdec.action {
            HookAction::Deny => {
                let ev = json!({"tool": tool.id, "hook_event": "post_tool_call", "execution_id": exec_id, "decided_by": hdec.decided_by, "reason": hdec.reason});
                ledger.log(ev.clone());
                let _ = record(ctx, ledger, "hook_denied", ev);
                withheld = Some("denied");
            }
            HookAction::EscalateHuman => {
                st.escalated.push(tool.id.clone());
                st.halted = true;
                let mut ev = json!({"tool": tool.id, "hook_event": "post_tool_call", "execution_id": exec_id, "decided_by": hdec.decided_by, "reason": hdec.reason});
                ledger.log(ev.clone());
                // The reviewer needs the flagged output. It is kept in the session log only.
                ev["withheld_output"] = json!({"evidence": evidence_opt, "resolved": out_resolved});
                if !images.is_empty() {
                    ev["withheld_output"]["images"] = json!(images);
                }
                let _ = record(ctx, ledger, "hook_escalated", ev);
                withheld = Some("escalated");
            }
            HookAction::Allow | HookAction::Defer => {
                if let Some(mp) = hdec.modified_payload {
                    if let Some(ev_txt) = mp.get("evidence").and_then(|v| v.as_str()) {
                        evidence_opt = Some(ev_txt.to_string());
                    }
                    if let Some(new) = mp.get("images").and_then(|v| serde_json::from_value(v.clone()).ok()) {
                        images = new;
                    }
                    if let Some(Value::Object(rmap)) = mp.get("resolved") {
                        out_resolved = rmap.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    }
                }
            }
        }
    }

    if withheld.is_some() {
        evidence_opt = None;
        images.clear();
        out_resolved.clear();
    }
    if !out_resolved.is_empty() {
        st.resolved_trust = EvidenceTrust::ExternalUntrusted;
    }
    for (k, v) in &out_resolved {
        st.resolved.insert(k.clone(), v.clone());
    }
    if evidence_opt.is_some() || !images.is_empty() {
        let text = evidence_opt.clone().unwrap_or_default();
        ledger.add_evidence(EvidenceItem::new_untrusted(src.clone(), text).with_images(images.clone()).with_hint(tool.id.clone()));
    }
    let mut done = json!({
        "tool": tool.id,
        "transport": tool.transport,
        "is_agent": is_agent,
        "idempotent": tool.idempotent,
        "execution_id": exec_id,
        "args": args,
        "source": src,
        "trust": EvidenceTrust::ExternalUntrusted,
        "evidence": evidence_opt,
        "resolved": out_resolved,
        "withheld": withheld,
    });
    if !images.is_empty() {
        done["images"] = json!(images);
    }
    if let (Some(s), Some(worked)) = (&mut st.search, worked) {
        s.record(&tool.id, worked);
        done["worked"] = json!(worked);
        done["goal_reached"] = json!(st.goal_reached);
    }
    let _ = record(ctx, ledger, "tool_completed", done);
    if withheld == Some("escalated") {
        Flow::Stop
    } else {
        Flow::Continue
    }
}

/// Everything a router run accumulates as it goes.
#[derive(Default)]
struct RunState {
    visited: BTreeSet<String>,
    /// Calls whose arguments were filled in, so that none is made twice.
    calls: BTreeSet<String>,
    blocked_tools: BTreeSet<String>,
    history: Vec<String>,
    resolved: BTreeMap<String, Value>,
    /// Least trusted source of any value in `resolved`.
    resolved_trust: EvidenceTrust,
    escalated: Vec<String>,
    telemetry: Telemetry,
    remaining_budget: f64,
    /// A `post_tool_call` hook sent a tool's output to a human, here or in a nested router.
    halted: bool,
    /// Evidence items the run was given. The rest came from tools.
    given: usize,
    /// What was tried where, when the pack has `[search]`.
    search: Option<Search>,
    search_spec: Option<SearchSpec>,
    /// The last tool said the goal is reached (`done_key`).
    goal_reached: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    Stop,
}

/// A tool the router picked. It cannot run until `authorize_call` accepts it.
struct ToolCall<'t> {
    tool: &'t ToolSpec,
    args: BTreeMap<String, Value>,
    execution_id: String,
}

impl<'t> ToolCall<'t> {
    fn new(session_id: &str, step: usize, tool: &'t ToolSpec, answers: &BTreeMap<String, DecisionAnswer>) -> Self {
        let args = extract_slots(tool, answers);
        let canon_args = serde_json::to_string(&args).unwrap_or_default();
        let execution_id = compute_execution_id(session_id, step, &tool.id, &canon_args);
        Self { tool, args, execution_id }
    }
}

/// A call that passed the required-input check and the `pre_tool_call` hooks.
/// Only `authorize_call` builds one, and the executors accept nothing else.
struct AuthorizedCall<'t> {
    call: ToolCall<'t>,
    env: DelegateEnvelope,
    /// Loaded subgraph for `self_recurse` tools.
    node: Option<NodeRef>,
}

enum Gate<'t> {
    Run(Box<AuthorizedCall<'t>>),
    Skip,
    Stop,
}

/// The single entry point for running tools: normal steps, parallel waves and `pre_stop`
/// overrides all come through here. Every call is authorized before any call runs, so a
/// wave that must escalate to a human has no partial effects.
fn dispatch_tools<'t>(
    pack: &RouterPack,
    input_id: &str,
    step: usize,
    calls: Vec<ToolCall<'t>>,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<Flow, ProviderError> {
    let mut authorized = Vec::with_capacity(calls.len());
    for call in calls {
        match authorize_call(pack, input_id, step, call, ledger, st, ctx)? {
            Gate::Run(c) => authorized.push(*c),
            Gate::Skip => {}
            Gate::Stop => return Ok(Flow::Stop),
        }
    }
    for c in &authorized {
        record_started(pack, step, c, ledger, ctx)?;
    }
    if authorized.len() > 1 {
        return execute_wave(pack, authorized, ledger, st, ctx);
    }
    match authorized.pop() {
        Some(call) => execute_single_tool(pack, input_id, call, ledger, st, ctx),
        None => Ok(Flow::Continue),
    }
}

/// Check required inputs, then `pre_tool_call` hooks.
fn authorize_call<'t>(
    pack: &RouterPack,
    input_id: &str,
    step: usize,
    mut call: ToolCall<'t>,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<Gate<'t>, ProviderError> {
    let tool = call.tool;
    let precond = verify_tool_preconditions(pack, tool, ledger, &mut st.telemetry, ctx)?;
    if !precond.scores.is_empty() {
        let ev = json!({
            "node": "ToolRouterPrecondition",
            "step": step,
            "tool": tool.id,
            "scores": precond.scores,
            "min_score": precond.min_score.map(round3),
            "threshold": tool.precondition_threshold.unwrap_or(pack.precondition_threshold),
            "passed": precond.missing.is_empty(),
        });
        ledger.log(ev.clone());
        let _ = record(ctx, ledger, "precondition_checked", ev);
    }
    let mut missing = precond.missing;
    // A resumed call keeps the arguments it started with.
    if let (true, true, Some(schema)) = (missing.is_empty(), call.args.is_empty(), &tool.input_schema) {
        let mut evidence = ledger.render_input();
        evidence.push_text(&format!("\n\nGOAL: {}", pack.goal));
        let request = FrontierRequest {
            model: pack.frontier_model.clone(),
            input: evidence,
            thinking_level: Some("low".into()),
            provider: pack.frontier_provider.clone(),
            base_url: pack.frontier_url.clone(),
            auth_env: pack.frontier_auth_env.clone(),
        };
        let (args, usage) = fill_args(&tool.description, schema, request, ctx.frontier)?;
        st.telemetry.record_frontier(&pack.frontier_model, &usage);
        match args {
            Ok(args) => call.args = args,
            Err(why) => missing.push(why),
        }
        let written = json!([tool.id, call.args]).to_string();
        if missing.is_empty() && !st.calls.insert(written) {
            // The same question gets the same answer: offer the other tools instead.
            st.blocked_tools.insert(tool.id.clone());
            return Ok(Gate::Skip);
        }
    }
    if !missing.is_empty() {
        let ev = json!({
            "node": "ToolRouterPrecondition",
            "step": step,
            "tool": tool.id,
            "missing": missing,
            "policy": pack.precondition_on_missing,
        });
        ledger.log(ev.clone());
        let _ = record(ctx, ledger, "precondition_missing", ev);
        if pack.precondition_on_missing == "block" {
            st.blocked_tools.insert(tool.id.clone());
            return Ok(Gate::Skip);
        }
        st.escalated
            .push(format!("{}:missing_preconditions({})", tool.id, missing.join(",")));
        return Ok(Gate::Stop);
    }

    let env = ledger
        .delegate_envelope(
            input_id,
            // An ACP agent does what the mode says, and asks before each change.
            if tool.mutating || (tool.transport == ToolTransport::Acp && pack.allow_mutating) { "mutating" } else { "readonly" },
            &st.resolved,
        )
        .with_execution_id(call.execution_id.clone())
        .with_args(call.args.clone());

    // `pre_tool_call` hook across ALL tool kinds and transports.
    if ctx.hooks.has_matching(
        HookEventKind::PreToolCall,
        Some(&tool.id),
        Some(&tool.transport),
        tool.mutating,
    ) {
        let hctx = HookContext::new(
            HookEventKind::PreToolCall,
            Some(tool.id.clone()),
            Some(tool.transport.clone()),
            tool.mutating,
            Some(call.execution_id.clone()),
            json!({"args": call.args, "cost": tool.cost, "kind": tool.kind}),
            env.clone(),
        );
        let hdec = ctx.hooks.evaluate(&hctx, ctx.hook_handler);
        hdec.merge_telemetry(&mut st.telemetry);
        let ev = json!({"tool": tool.id, "hook_event": "pre_tool_call", "decided_by": hdec.decided_by, "reason": hdec.reason});
        match hdec.action {
            HookAction::Deny => {
                st.blocked_tools.insert(tool.id.clone());
                ledger.log(ev.clone());
                let _ = record(ctx, ledger, "hook_denied", ev);
                return Ok(Gate::Skip);
            }
            HookAction::EscalateHuman => {
                st.escalated.push(tool.id.clone());
                ledger.log(ev.clone());
                let _ = record(ctx, ledger, "hook_escalated", ev);
                return Ok(Gate::Stop);
            }
            HookAction::Allow | HookAction::Defer => {}
        }
    }
    let node = resolve_node(pack, tool, ctx)?;
    Ok(Gate::Run(Box::new(AuthorizedCall { call, env, node })))
}

fn mark_dispatched(tool: &ToolSpec, st: &mut RunState) {
    st.visited.insert(tool.id.clone());
    st.history.push(tool.id.clone());
    st.remaining_budget -= tool.cost;
    st.telemetry.tool_calls += 1;
    if tool.kind == ToolKind::CodingAgent {
        st.telemetry.agent_calls += 1;
    }
}

/// Append to the session log. A failed write is kept in the Lane 3 trace and reported to the
/// caller, which decides whether the run may go on.
fn record(
    ctx: &mut RuntimeContext<'_, '_>,
    ledger: &mut ProvenanceLedger,
    kind: &str,
    payload: Value,
) -> Result<(), String> {
    let Some(rec) = ctx.recorder.as_deref_mut() else {
        return Ok(());
    };
    rec.emit(kind, payload).inspect_err(|e| {
        ledger.log(json!({"node": "SessionRecorder", "event": kind, "write_error": e}));
    })
}

/// Record `tool_started` before the tool runs, so resume can tell "never ran" from
/// "may have run". If the write fails, a tool whose effects cannot be repeated must not run.
fn record_started(
    pack: &RouterPack,
    step: usize,
    c: &AuthorizedCall<'_>,
    ledger: &mut ProvenanceLedger,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<(), ProviderError> {
    let tool = c.call.tool;
    if matches!(tool.kind, ToolKind::Stop | ToolKind::EscalateHuman) {
        return Ok(());
    }
    let mut effects = Effects { mutating: tool.mutating, idempotent: tool.idempotent };
    if let Some(node) = &c.node {
        effects = effects.and(node_effects(node, pack.allow_mutating, ctx.node_loader, pack.max_recurse_depth));
    }
    let started = json!({
        "tool": tool.id,
        "step": step,
        "args": c.call.args,
        "execution_id": c.call.execution_id,
        "idempotent": effects.idempotent,
        "mutating": effects.mutating,
    });
    match record(ctx, ledger, "tool_started", started) {
        Err(e) if effects.mutating || !effects.idempotent => Err(ProviderError::Tool(
            tool.id.clone(),
            format!("not run: could not record tool_started in the session log: {e}"),
        )),
        _ => Ok(()),
    }
}

#[derive(Clone, Copy)]
struct Effects {
    mutating: bool,
    idempotent: bool,
}

impl Effects {
    fn and(self, other: Effects) -> Effects {
        Effects {
            mutating: self.mutating || other.mutating,
            idempotent: self.idempotent && other.idempotent,
        }
    }
}

/// What re-running a subgraph could repeat. A nested router's own steps are not logged, so a
/// second run may choose other tools or args and issue other execution ids. It is therefore
/// safe to re-run only if every tool it may call is read-only and idempotent. If a nested
/// pack cannot be inspected, assume the worst.
fn node_effects(node: &NodeRef, allow_mutating: bool, loader: &dyn NodeLoader, depth: usize) -> Effects {
    let mut effects = Effects { mutating: false, idempotent: true };
    let NodeRef::Router(router) = node else {
        return effects;
    };
    let allow_mutating = allow_mutating && router.allow_mutating;
    for t in router.tools.iter().filter(|t| allow_mutating || !t.mutating) {
        effects = effects.and(Effects { mutating: t.mutating, idempotent: t.idempotent && !t.mutating });
        if t.kind == ToolKind::SelfRecurse {
            effects = effects.and(match t.called_pack().map(|path| loader.load_node(path)) {
                Some(Ok(n)) if depth > 0 => node_effects(&n, allow_mutating, loader, depth - 1),
                _ => Effects { mutating: true, idempotent: false },
            });
        }
    }
    effects
}

/// Load the subgraph behind a `self_recurse` tool, enforcing the depth and cycle limits.
fn resolve_node(
    pack: &RouterPack,
    tool: &ToolSpec,
    ctx: &RuntimeContext<'_, '_>,
) -> Result<Option<NodeRef>, ProviderError> {
    if tool.kind != ToolKind::SelfRecurse {
        return Ok(None);
    }
    let path = tool
        .called_pack()
        .ok_or_else(|| ProviderError::Tool(tool.id.clone(), "missing node_pack / cascade_pack path".into()))?;
    if ctx.depth >= pack.max_recurse_depth {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            format!("max_recurse_depth={} exceeded", pack.max_recurse_depth),
        ));
    }
    let node = ctx.node_loader.load_node(path)?;
    if ctx.active_packs.contains(node.name()) {
        return Err(ProviderError::Tool(
            tool.id.clone(),
            format!("cycle detected invoking recursive pack '{}'", node.name()),
        ));
    }
    Ok(Some(node))
}

/// A tool the log shows as started but not finished.
struct InterruptedCall {
    tool: String,
    args: BTreeMap<String, Value>,
    execution_id: String,
    idempotent: bool,
    step: usize,
}

/// Tools that started and never finished, in start order.
fn interrupted_calls(events: &[SessionEvent]) -> Vec<InterruptedCall> {
    let mut open: Vec<InterruptedCall> = Vec::new();
    for ev in events {
        let text = |key: &str| ev.payload.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
        let finished = match ev.kind.as_str() {
            "tool_started" => false,
            "tool_completed" | "self_recurse_completed" | "frontier_completed" => true,
            "hook_denied" | "hook_escalated" => text("hook_event") == "post_tool_call",
            _ => continue,
        };
        let execution_id = text("execution_id");
        if finished {
            open.retain(|c| c.execution_id != execution_id);
        } else if ev.kind == "tool_started" && !open.iter().any(|c| c.execution_id == execution_id) {
            open.push(InterruptedCall {
                tool: text("tool"),
                args: ev
                    .payload
                    .get("args")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default(),
                execution_id,
                idempotent: ev.payload.get("idempotent").and_then(|v| v.as_bool()).unwrap_or(false),
                step: ev.payload.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            });
        }
    }
    open
}

/// Settle interrupted tools before the router chooses anything new. An idempotent tool runs
/// again with its original args and execution_id. Any other tool may already have taken
/// effect, so a human decides and nothing runs.
fn finish_interrupted_calls(
    pack: &RouterPack,
    input_id: &str,
    resume_events: &[SessionEvent],
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<Flow, ProviderError> {
    let mut rerun = Vec::new();
    let mut flow = Flow::Continue;
    for c in interrupted_calls(resume_events) {
        let tool = pack.tools.iter().find(|t| t.id == c.tool);
        let reason = match tool {
            None => "tool is no longer in the pack",
            Some(t) if !(c.idempotent && t.idempotent) => "non-idempotent tool may already have run",
            Some(t) if t.mutating && !pack.allow_mutating => "mutating tools are not allowed in this run",
            Some(t) => {
                if !st.blocked_tools.contains(&t.id) {
                    rerun.push((t, c));
                }
                continue;
            }
        };
        flow = Flow::Stop;
        st.escalated.push(format!("{}:interrupted({})", c.tool, c.execution_id));
        let ev = json!({"tool": c.tool, "execution_id": c.execution_id, "args": c.args, "reason": reason});
        ledger.log(ev.clone());
        let already_recorded = resume_events.iter().any(|e| {
            e.kind == "resume_escalated"
                && e.payload.get("execution_id").and_then(|v| v.as_str()) == Some(c.execution_id.as_str())
        });
        if !already_recorded {
            let _ = record(ctx, ledger, "resume_escalated", ev);
        }
    }
    for (tool, c) in rerun {
        if flow == Flow::Stop {
            break;
        }
        let call = ToolCall { tool, args: c.args, execution_id: c.execution_id };
        flow = dispatch_tools(pack, input_id, c.step, vec![call], ledger, st, ctx)?;
    }
    Ok(flow)
}

/// Run read-only, idempotent tools together.
fn execute_wave(
    pack: &RouterPack,
    calls: Vec<AuthorizedCall<'_>>,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<Flow, ProviderError> {
    let batch: Vec<(&ToolSpec, &DelegateEnvelope, String)> = calls
        .iter()
        .map(|c| (c.call.tool, &c.env, c.call.execution_id.clone()))
        .collect();
    let exec_base = ExecutionContext {
        allow_mutating: pack.allow_mutating,
        execution_id: "",
        hooks: ctx.hooks,
        hook_handler: ctx.hook_handler,
    };
    let results = ctx.executor.execute_batch(&batch, &exec_base);
    let mut first_err = None;
    let mut flow = Flow::Continue;
    for (c, out) in calls.iter().zip(results) {
        // Keep every finished result, so resume re-runs only the tools that failed.
        let out = match out {
            Ok(out) => out,
            Err(e) => {
                first_err.get_or_insert(e);
                continue;
            }
        };
        mark_dispatched(c.call.tool, st);
        if finalize_tool_output(c.call.tool, &c.env, &c.call.execution_id, &c.call.args, out, ledger, st, ctx) == Flow::Stop {
            flow = Flow::Stop;
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok(flow)
}

fn execute_single_tool(
    pack: &RouterPack,
    input_id: &str,
    authorized: AuthorizedCall<'_>,
    ledger: &mut ProvenanceLedger,
    st: &mut RunState,
    ctx: &mut RuntimeContext<'_, '_>,
) -> Result<Flow, ProviderError> {
    let AuthorizedCall { call: ToolCall { tool, args, execution_id: exec_id }, env, node } = authorized;
    mark_dispatched(tool, st);

    match tool.kind {
        ToolKind::Tool | ToolKind::CodingAgent => {
            let exec_ctx = ExecutionContext {
                allow_mutating: pack.allow_mutating,
                execution_id: &exec_id,
                hooks: ctx.hooks,
                hook_handler: ctx.hook_handler,
            };
            let out = match ctx.executor.execute_with_context(tool, &env, &exec_ctx) {
                // What went wrong is evidence too: the next step can correct it.
                Err(e) if pack.continue_on_error => ToolOutput { evidence: Some(format!("FAILED: {e}")), ..Default::default() },
                out => out?,
            };
            return Ok(finalize_tool_output(tool, &env, &exec_id, &args, out, ledger, st, ctx));
        }
        ToolKind::SelfRecurse => {
            let node = node.ok_or_else(|| {
                ProviderError::Tool(tool.id.clone(), "self_recurse tool has no loaded node".into())
            })?;
            let src = format!("self_recurse:{}:{}", node.kind_str(), node.name());
            let mut nested_escalations: Vec<String> = Vec::new();
            let (summary_val, ev_text, trust, sub_tel) = match node {
                NodeRef::Cascade(sub_pack) => {
                    let sub_res = run_cascade(&sub_pack, ledger, ctx.decision, ctx.frontier)?;
                    let sub_summary: BTreeMap<String, String> = sub_res
                        .outcomes
                        .iter()
                        .map(|(k, v)| (k.clone(), v.final_value.clone()))
                        .collect();
                    let ev_t = ledger.evidence().last().map(|e| e.text.clone()).unwrap_or_default();
                    (serde_json::to_value(&sub_summary).unwrap_or(Value::Null), ev_t, EvidenceTrust::ModelDerived, sub_res.telemetry)
                }
                NodeRef::Dag(dag_pack) => {
                    let sub_res = run_dag(&dag_pack, ledger, ctx.decision, ctx.frontier)?;
                    let mut sub_summary: BTreeMap<String, String> = sub_res
                        .outcomes
                        .iter()
                        .map(|(k, v)| (k.clone(), v.final_value.clone()))
                        .collect();
                    // Tell the parent about nodes that could not be decided, not only those that ran.
                    sub_summary.extend(sub_res.blocked.iter().map(|k| (k.clone(), UNRESOLVED.to_string())));
                    let ev_t = serde_json::to_string(&sub_summary).unwrap_or_default();
                    ledger.add_evidence(EvidenceItem::new_model_derived(src.clone(), ev_t.clone()).with_hint(tool.id.clone()));
                    (serde_json::to_value(&sub_summary).unwrap_or(Value::Null), ev_t, EvidenceTrust::ModelDerived, sub_res.telemetry)
                }
                NodeRef::Domain(dom_pack) => {
                    if ledger.has_images() {
                        return Err(ProviderError::Tool(tool.id.clone(), "domain packs read text only, and the ledger holds pictures".into()));
                    }
                    let raw = ledger.render_for_model();
                    let noop_oracle = |_ax: &AxisSpec| UNABLE_TO_DETERMINE.to_string();
                    let sub_res = run_domain_pack(&dom_pack, input_id, &raw, ctx.decision, &noop_oracle)?;
                    let ev_t = json!({"emitted_codes": sub_res.emitted_codes, "resolved": sub_res.resolved, "pending_queries": sub_res.pending_queries});
                    let ev_str = serde_json::to_string(&ev_t).unwrap_or_default();
                    ledger.add_evidence(EvidenceItem::new_model_derived(src.clone(), ev_str.clone()).with_hint(tool.id.clone()));
                    (ev_t, ev_str, EvidenceTrust::ModelDerived, sub_res.telemetry)
                }
                NodeRef::Router(mut sub_router) => {
                    sub_router.budget = sub_router.budget.min(st.remaining_budget.max(0.0));
                    sub_router.allow_mutating = sub_router.allow_mutating && pack.allow_mutating;
                    let mut child_active = ctx.active_packs.clone();
                    child_active.insert(sub_router.name.clone());
                    // The caller's hooks decide first, so a nested pack can add limits but not lift any.
                    let hooks = HookChain::new([ctx.hooks.hooks(), &sub_router.hooks].concat());
                    let mut child_ctx = RuntimeContext {
                        decision: ctx.decision,
                        frontier: ctx.frontier,
                        executor: ctx.executor,
                        hooks: &hooks,
                        hook_handler: ctx.hook_handler,
                        node_loader: ctx.node_loader,
                        recorder: None,
                        session_id: format!("{}::{}", ctx.session_id, sub_router.name),
                        depth: ctx.depth + 1,
                        active_packs: child_active,
                    };
                    let mut child_ledger = ledger.clone();
                    let sub_run = run_router_tracked(&sub_router, input_id, &mut child_ledger, &[], &mut child_ctx)?;
                    let sub_res = sub_run.result;
                    if sub_run.halted {
                        nested_escalations = sub_res.escalated.iter().map(|e| format!("{}/{e}", tool.id)).collect();
                    }
                    // The projection relays the child's resolved values, so it is no more trusted than they are.
                    let trust = sub_run.resolved_trust.max(EvidenceTrust::ModelDerived);
                    let projected = json!({"tool_path": sub_res.tool_path, "resolved": sub_res.resolved, "escalated": sub_res.escalated});
                    let ev_str = serde_json::to_string(&projected).unwrap_or_default();
                    ledger.add_evidence(EvidenceItem::new(src.clone(), ev_str.clone()).with_trust(trust).with_hint(tool.id.clone()));
                    (projected, ev_str, trust, sub_res.telemetry)
                }
            };
            st.telemetry.merge(&sub_tel);
            st.resolved.insert(tool.id.clone(), summary_val.clone());
            st.resolved_trust = st.resolved_trust.max(trust);
            let _ = record(ctx, ledger, "self_recurse_completed", json!({
                "tool": tool.id,
                "source": src,
                "trust": trust,
                "execution_id": exec_id,
                "evidence": ev_text,
                "summary": summary_val,
                "telemetry": sub_tel,
                "halted_by": nested_escalations,
            }));
            if !nested_escalations.is_empty() {
                st.escalated.extend(nested_escalations);
                st.halted = true;
                return Ok(Flow::Stop);
            }
        }
        ToolKind::FrontierLlm => {
            let prompt_tmpl = tool.prompt.as_deref().unwrap_or(
                "Synthesize a concise, grounded summary using ONLY the evidence below. Do not invent facts.",
            );
            let target_model = tool.model.as_deref().unwrap_or(&pack.frontier_model);
            let mut full_prompt = Input::from(format!("{prompt_tmpl}\n\n"));
            full_prompt.append(ledger.render_input());
            let fresp = ctx.frontier.generate(&FrontierRequest {
                model: target_model.to_string(),
                input: full_prompt,
                thinking_level: tool.thinking_level.clone().or_else(|| Some("low".into())),
                provider: tool.llm_provider.clone().or_else(|| pack.frontier_provider.clone()),
                base_url: tool.url.clone().or_else(|| pack.frontier_url.clone()),
                auth_env: tool.auth_env.clone().or_else(|| pack.frontier_auth_env.clone()),
            })?;
            let billed_model = if fresp.model.is_empty() { target_model } else { fresp.model.as_str() };
            let fcost = st.telemetry.record_frontier(billed_model, &fresp.usage);
            st.resolved.insert(tool.id.clone(), Value::String(fresp.text.clone()));
            st.resolved_trust = st.resolved_trust.max(EvidenceTrust::ModelDerived);
            let src = format!("frontier:{}:{billed_model}", tool.id);
            ledger.add_evidence(EvidenceItem::new_model_derived(src.clone(), fresp.text.clone()).with_hint(tool.id.clone()));
            let _ = record(ctx, ledger, "frontier_completed", json!({
                "tool": tool.id,
                "model": billed_model,
                "execution_id": exec_id,
                "source": src,
                "trust": EvidenceTrust::ModelDerived,
                "text": fresp.text,
                "usage": fcost,
            }));
        }
        ToolKind::Stop => return Ok(Flow::Stop),
        ToolKind::EscalateHuman => {
            st.escalated.push(tool.id.clone());
            return Ok(Flow::Stop);
        }
    }
    Ok(Flow::Continue)
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{HookBackend, HookFailMode, HookSpec};
    use crate::provider::{DecisionResponse, FrontierResponse, ToolOutput};
    use crate::session::MemorySessionStore;
    use crate::spec::ToolTransport;
    use crate::telemetry::ApiUsage;
    use std::cell::RefCell;

    fn mk_tool(id: &str, mutating: bool, cost: f64) -> ToolSpec {
        let tool = ToolSpec::new(id.into(), id.into(), ToolKind::Tool, ToolTransport::Subprocess, cost);
        ToolSpec { mutating, idempotent: !mutating, ..tool }
    }

    struct MenuDec;
    impl DecisionProvider for MenuDec {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            let mut answers = BTreeMap::new();
            answers.insert("__goal_done__".into(), DecisionAnswer::Noul { noul: 0.1, confidence: 0.9 });
            if let Some(DecisionQuestion::Choice { criteria, .. }) = req.questions.get("__next_tool__") {
                assert!(!criteria.contains_key("nuke_db"));
                let pick = if criteria.contains_key("calc") { "calc" } else { "stop" };
                let mut probs = BTreeMap::new();
                probs.insert(pick.into(), 0.95);
                answers.insert(
                    "__next_tool__".into(),
                    DecisionAnswer::Choice {
                        choice: pick.into(),
                        confidence: 0.95,
                        probabilities: probs,
                    },
                );
            }
            if req.questions.contains_key("calc__slot__env") {
                answers.insert(
                    "calc__slot__env".into(),
                    DecisionAnswer::Choice {
                        choice: "staging".into(),
                        confidence: 0.92,
                        probabilities: BTreeMap::new(),
                    },
                );
            }
            Ok(DecisionResponse { answers, usage: ApiUsage::default() })
        }
    }

    struct UnusedFront;
    impl FrontierProvider for UnusedFront {
        fn generate(&self, _req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
            unreachable!("not called")
        }
    }

    struct AssertNoLeakExec {
        ran: RefCell<Vec<String>>,
        last_exec_id: RefCell<Option<String>>,
        last_env_arg: RefCell<Option<String>>,
    }
    impl ToolExecutor for AssertNoLeakExec {
        fn execute(&self, tool: &ToolSpec, env: &crate::ledger::DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
            let wire = serde_json::to_string(env).unwrap();
            assert!(!wire.contains("scratchpad"));
            self.ran.borrow_mut().push(tool.id.clone());
            *self.last_exec_id.borrow_mut() = env.execution_id.clone();
            *self.last_env_arg.borrow_mut() = env.args.get("env").and_then(|v| v.as_str()).map(|s| s.to_string());
            Ok(ToolOutput {
                evidence: Some("shortfall=720000".into()),
                images: Vec::new(),
                resolved: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn blocks_mutating_tool_extracts_slots_sets_execution_id_and_supports_resume_shadow_replay() {
        let mut calc = mk_tool("calc", false, 1.0);
        calc.slots.insert(
            "env".into(),
            SlotSpec::Enum {
                instructions: "target environment".into(),
                values: BTreeMap::from([("staging".into(), "staging".into()), ("prod".into(), "prod".into())]),
            },
        );
        let pack = RouterPack {
            name: "test".into(),
            description: String::new(),
            goal: "check cap".into(),
            decision_model: "gemini-decision-2".into(),
            frontier_model: "gemini-4-helium".into(),
            frontier_provider: None,
            frontier_url: None,
            frontier_auth_env: None,
            max_steps: 4,
            budget: 10.0,
            allow_mutating: false,
            th_stop: 0.85,
            max_recurse_depth: 3,
            parallel_wave: false,
            wave_min_prob: 0.2,
            max_wave_size: 4,
            precondition_threshold: 0.5,
            precondition_on_missing: "escalate_human".into(),
            hooks: vec![],
            evidence_window: None,
            continue_on_error: false,
            search: None,
            tools: vec![calc, mk_tool("nuke_db", true, 0.1)],
        };
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("raw", "cap=0.5x"));
        let exec = AssertNoLeakExec {
            ran: RefCell::new(vec![]),
            last_exec_id: RefCell::new(None),
            last_env_arg: RefCell::new(None),
        };
        let mut store = MemorySessionStore::default();
        {
            let mut rec = SessionRecorder::new("sess-1", &mut store).unwrap();
            let res = run_router(
                &pack,
                "doc-1",
                &mut ledger,
                &MenuDec,
                &UnusedFront,
                &exec,
                &|_| Err(ProviderError::Tool("none".into(), "unused".into())),
                Some(&mut rec),
            )
            .unwrap();
            assert_eq!(res.tool_path, vec!["calc".to_string()]);
            assert!(exec.last_exec_id.borrow().as_ref().unwrap().starts_with("exec_"));
            assert_eq!(exec.last_env_arg.borrow().as_deref(), Some("staging"));
        }

        // Offline replay reconstructs exact path with zero network/tool calls!
        let replayed = replay_router("test", store.events());
        assert_eq!(replayed.tool_path, vec!["calc".to_string()]);
        assert_eq!(replayed.telemetry.tool_calls, 1);

        // Shadow replay with a deny hook on calc reports would_deny=1!
        let strict = HookChain::new(vec![HookSpec {
            id: "deny_calc".into(),
            description: "shadow test".into(),
            on: vec![HookEventKind::PreToolCall],
            match_tools: vec!["calc".into()],
            match_transports: vec![],
            only_mutating: false,
            backend: HookBackend::Deny { reason: Some("blocked in shadow".into()) },
            on_error: HookFailMode::Deny,
        }]);
        let shadow = replay_router_with_hooks("test", store.events(), &strict, &StaticHookHandler);
        assert_eq!(shadow.checked_tool_events, 1);
        assert_eq!(shadow.would_deny, 1);

        // Resume skips already-completed `calc` tool!
        let exec2 = AssertNoLeakExec {
            ran: RefCell::new(vec![]),
            last_exec_id: RefCell::new(None),
            last_env_arg: RefCell::new(None),
        };
        let mut ledger2 = ProvenanceLedger::new();
        ledger2.add_evidence(EvidenceItem::new("raw", "cap=0.5x"));
        let resumed = run_router_with_resume(
            &pack,
            "doc-1",
            &mut ledger2,
            &MenuDec,
            &UnusedFront,
            &exec2,
            &|_| Err(ProviderError::Tool("none".into(), "unused".into())),
            store.events(),
            None,
        )
        .unwrap();
        assert_eq!(resumed.tool_path, vec!["calc".to_string()]);
        assert!(exec2.ran.borrow().is_empty(), "calc must not re-run on resume!");
    }

    #[test]
    fn speculative_parallel_wave_selects_eligible_readonly_tools() {
        struct WaveDec;
        impl DecisionProvider for WaveDec {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                let mut answers = BTreeMap::new();
                answers.insert("__goal_done__".into(), DecisionAnswer::Noul { noul: 0.1, confidence: 0.9 });
                if let Some(DecisionQuestion::Choice { criteria, .. }) = req.questions.get("__next_tool__") {
                    if criteria.contains_key("a") {
                        let probs = BTreeMap::from([("a".into(), 0.55), ("b".into(), 0.35), ("stop".into(), 0.10)]);
                        answers.insert("__next_tool__".into(), DecisionAnswer::Choice { choice: "a".into(), confidence: 0.55, probabilities: probs });
                    } else {
                        answers.insert("__next_tool__".into(), DecisionAnswer::Choice { choice: "stop".into(), confidence: 0.99, probabilities: BTreeMap::new() });
                    }
                }
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        let pack = RouterPack {
            name: "wave".into(),
            description: String::new(),
            goal: "gather a and b".into(),
            decision_model: "gemini-decision-2".into(),
            frontier_model: "gemini-4-helium".into(),
            frontier_provider: None,
            frontier_url: None,
            frontier_auth_env: None,
            max_steps: 4,
            budget: 10.0,
            allow_mutating: false,
            th_stop: 0.85,
            max_recurse_depth: 3,
            parallel_wave: true,
            wave_min_prob: 0.25,
            max_wave_size: 3,
            precondition_threshold: 0.5,
            precondition_on_missing: "escalate_human".into(),
            hooks: vec![],
            evidence_window: None,
            continue_on_error: false,
            search: None,
            tools: vec![mk_tool("a", false, 1.0), mk_tool("b", false, 1.0)],
        };
        let mut ledger = ProvenanceLedger::new();
        let exec = AssertNoLeakExec {
            ran: RefCell::new(vec![]),
            last_exec_id: RefCell::new(None),
            last_env_arg: RefCell::new(None),
        };
        let res = run_router(&pack, "doc-w", &mut ledger, &WaveDec, &UnusedFront, &exec, &|_| Err(ProviderError::Tool("x".into(), "x".into())), None).unwrap();
        assert_eq!(res.tool_path, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(res.steps[0].wave_tools, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn precondition_gate_blocks_dispatch_when_required_input_missing() {
        struct PrecondDec;
        impl DecisionProvider for PrecondDec {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                let mut answers = BTreeMap::new();
                if req.questions.contains_key("__next_tool__") {
                    answers.insert("__goal_done__".into(), DecisionAnswer::Noul { noul: 0.05, confidence: 0.95 });
                    answers.insert(
                        "__next_tool__".into(),
                        DecisionAnswer::Choice {
                            choice: "book_train".into(),
                            confidence: 0.96,
                            probabilities: BTreeMap::from([("book_train".into(), 0.96), ("stop".into(), 0.04)]),
                        },
                    );
                } else {
                    answers.insert("req__origin".into(), DecisionAnswer::Noul { noul: 0.92, confidence: 0.92 });
                    answers.insert("req__date".into(), DecisionAnswer::Noul { noul: 0.08, confidence: 0.92 });
                    answers.insert("exact_fit".into(), DecisionAnswer::Noul { noul: 0.90, confidence: 0.90 });
                }
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        let mut t = mk_tool("book_train", false, 1.0);
        t.required_inputs = vec![
            crate::spec::RequiredInputSpec { name: "origin".into(), description: "departure city".into(), check_instructions: None },
            crate::spec::RequiredInputSpec { name: "date".into(), description: "travel date".into(), check_instructions: None },
        ];
        t.verify_exact_fit = true;
        let pack = RouterPack {
            name: "precond".into(),
            description: String::new(),
            goal: "find me a train from Boston".into(),
            decision_model: "gemini-decision-2".into(),
            frontier_model: "gemini-4-helium".into(),
            frontier_provider: None,
            frontier_url: None,
            frontier_auth_env: None,
            max_steps: 3,
            budget: 5.0,
            allow_mutating: false,
            th_stop: 0.85,
            max_recurse_depth: 3,
            parallel_wave: false,
            wave_min_prob: 0.2,
            max_wave_size: 4,
            precondition_threshold: 0.5,
            precondition_on_missing: "escalate_human".into(),
            hooks: vec![],
            evidence_window: None,
            continue_on_error: false,
            search: None,
            tools: vec![t],
        };
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("user", "find me a train from Boston"));
        let exec = AssertNoLeakExec {
            ran: RefCell::new(vec![]),
            last_exec_id: RefCell::new(None),
            last_env_arg: RefCell::new(None),
        };
        let res = run_router(&pack, "req-1", &mut ledger, &PrecondDec, &UnusedFront, &exec, &|_| Err(ProviderError::Tool("x".into(), "x".into())), None).unwrap();
        assert!(exec.ran.borrow().is_empty(), "tool must NOT execute when required input `date` is missing!");
        assert!(res.escalated.iter().any(|e| e.contains("book_train:missing_preconditions(date)")));
    }
}
