use crate::cascade::run_cascade;
use crate::ledger::{EvidenceItem, ProvenanceLedger};
use crate::provider::{
    DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, FrontierProvider,
    FrontierRequest, ProviderError, ToolExecutor,
};
use crate::session::{SessionEvent, SessionRecorder};
use crate::spec::{CascadePack, RouterPack, ToolKind, ToolSpec};
use crate::telemetry::Telemetry;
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

/// Offline deterministic replay of a saved `events.jsonl` session log (zero network calls).
pub fn replay_router(pack_name: &str, events: &[SessionEvent]) -> RouterResult {
    let mut tool_path = Vec::new();
    let mut escalated = Vec::new();
    let mut resolved = BTreeMap::new();
    let mut evidence_sources = Vec::new();
    let mut steps = Vec::new();
    let mut telemetry = Telemetry::default();

    for ev in events {
        match ev.kind.as_str() {
            "router_step" => {
                let p_done = ev.payload.get("p_goal_done").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let chosen = ev.payload.get("chosen_tool").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let conf = ev.payload.get("conf").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let stop_reason = ev.payload.get("stop_reason").and_then(|v| v.as_str()).map(|s| s.to_string());
                let step = ev.payload.get("step").and_then(|v| v.as_u64()).unwrap_or(steps.len() as u64) as usize;
                if stop_reason.as_deref() == Some("escalate_human") {
                    escalated.push(pack_name.to_string());
                }
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut telemetry, true, u);
                }
                steps.push(RouterStep { step, p_goal_done: p_done, chosen_tool: chosen, conf, stop_reason });
            }
            "tool_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    tool_path.push(tid.to_string());
                    telemetry.tool_calls += 1;
                    if ev.payload.get("is_agent").and_then(|v| v.as_bool()).unwrap_or(false) {
                        telemetry.agent_calls += 1;
                    }
                    if let Some(src) = ev.payload.get("source").and_then(|v| v.as_str()) {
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
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    tool_path.push(tid.to_string());
                    telemetry.tool_calls += 1;
                    if let Some(sum) = ev.payload.get("summary") {
                        resolved.insert(tid.to_string(), sum.clone());
                    }
                    if let Some(src) = ev.payload.get("source").and_then(|v| v.as_str()) {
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
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    tool_path.push(tid.to_string());
                    telemetry.tool_calls += 1;
                    if let Some(txt) = ev.payload.get("text") {
                        resolved.insert(tid.to_string(), txt.clone());
                    }
                    if let Some(src) = ev.payload.get("source").and_then(|v| v.as_str()) {
                        evidence_sources.push(src.to_string());
                    }
                }
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut telemetry, false, u);
                }
            }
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

#[allow(clippy::too_many_arguments)]
pub fn run_router(
    pack: &RouterPack,
    input_id: &str,
    ledger: &mut ProvenanceLedger,
    decision_provider: &dyn DecisionProvider,
    frontier_provider: &dyn FrontierProvider,
    tool_executor: &dyn ToolExecutor,
    cascade_loader: &dyn Fn(&str) -> Result<CascadePack, ProviderError>,
    mut recorder: Option<&mut SessionRecorder<'_>>,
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
        recorder.as_deref_mut(),
    )
}

/// Closed-set Graph Traversal / Tool Router with durable `--resume` fast-forwarding.
///
/// *The tool itself is a closed-set choice*: `gemini-decision-2` picks strictly from
/// policy-filtered `ToolSpec` items across local `subprocess`/`bash`, `mcp`, `acp`, `a2a`,
/// `self_recurse`, `frontier_llm`, `stop`, and `escalate_human`.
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
    mut recorder: Option<&mut SessionRecorder<'_>>,
) -> Result<RouterResult, ProviderError> {
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut history: Vec<String> = Vec::new();
    let mut resolved: BTreeMap<String, Value> = BTreeMap::new();
    let mut escalated: Vec<String> = Vec::new();
    let mut steps: Vec<RouterStep> = Vec::new();
    let mut telemetry = Telemetry::default();
    let mut remaining_budget = pack.budget;

    // Fast-forward already-completed durable events on --resume (never re-runs finished tools!).
    for ev in resume_events {
        match ev.kind.as_str() {
            "router_step" => {
                if let Some(u) = ev.payload.get("usage") {
                    merge_usage_json(&mut telemetry, true, u);
                }
                let p_done = ev.payload.get("p_goal_done").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let chosen = ev.payload.get("chosen_tool").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let conf = ev.payload.get("conf").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let stop_reason = ev.payload.get("stop_reason").and_then(|v| v.as_str()).map(|s| s.to_string());
                let step = ev.payload.get("step").and_then(|v| v.as_u64()).unwrap_or(steps.len() as u64) as usize;
                steps.push(RouterStep { step, p_goal_done: p_done, chosen_tool: chosen, conf, stop_reason });
            }
            "tool_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    visited.insert(tid.to_string());
                    history.push(tid.to_string());
                    if let Some(t) = pack.tools.iter().find(|x| x.id == tid) {
                        remaining_budget -= t.cost;
                    }
                    telemetry.tool_calls += 1;
                    if ev.payload.get("is_agent").and_then(|v| v.as_bool()).unwrap_or(false) {
                        telemetry.agent_calls += 1;
                    }
                    if let Some(res_obj) = ev.payload.get("resolved").and_then(|v| v.as_object()) {
                        for (k, v) in res_obj {
                            resolved.insert(k.clone(), v.clone());
                        }
                    }
                    if let Some(txt) = ev.payload.get("evidence").and_then(|v| v.as_str()) {
                        let src = ev.payload.get("source").and_then(|v| v.as_str()).unwrap_or(tid);
                        ledger.add_evidence(EvidenceItem::new(src, txt).with_hint(tid));
                    }
                }
            }
            "self_recurse_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    visited.insert(tid.to_string());
                    history.push(tid.to_string());
                    if let Some(t) = pack.tools.iter().find(|x| x.id == tid) {
                        remaining_budget -= t.cost;
                    }
                    telemetry.tool_calls += 1;
                    if let Some(sum) = ev.payload.get("summary") {
                        resolved.insert(tid.to_string(), sum.clone());
                    }
                    if let Some(txt) = ev.payload.get("evidence").and_then(|v| v.as_str()) {
                        let src = ev.payload.get("source").and_then(|v| v.as_str()).unwrap_or(tid);
                        ledger.add_evidence(EvidenceItem::new(src, txt).with_hint(tid));
                    }
                    if let Some(sub_tel) = ev
                        .payload
                        .get("telemetry")
                        .and_then(|v| serde_json::from_value::<Telemetry>(v.clone()).ok())
                    {
                        telemetry.merge(&sub_tel);
                    }
                }
            }
            "frontier_completed" => {
                if let Some(tid) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    visited.insert(tid.to_string());
                    history.push(tid.to_string());
                    if let Some(t) = pack.tools.iter().find(|x| x.id == tid) {
                        remaining_budget -= t.cost;
                    }
                    telemetry.tool_calls += 1;
                    if let Some(txt) = ev.payload.get("text").and_then(|v| v.as_str()) {
                        resolved.insert(tid.to_string(), Value::String(txt.to_string()));
                        let src = ev.payload.get("source").and_then(|v| v.as_str()).unwrap_or(tid);
                        ledger.add_evidence(EvidenceItem::new(src, txt).with_hint(tid));
                    }
                    if let Some(u) = ev.payload.get("usage") {
                        merge_usage_json(&mut telemetry, false, u);
                    }
                }
            }
            _ => {}
        }
    }

    let start_step = steps.len();
    for step in start_step..pack.max_steps {
        let legal: Vec<&ToolSpec> = pack
            .tools
            .iter()
            .filter(|t| t.repeatable || !visited.contains(&t.id))
            .filter(|t| t.cost <= remaining_budget)
            .filter(|t| pack.allow_mutating || !t.mutating)
            .filter(|t| history.len() >= t.min_prior_tools)
            .filter(|t| t.requires_tools.iter().all(|r| visited.contains(r)))
            .collect();

        if legal.is_empty() {
            let ev = json!({"node": "ToolRouter", "step": step, "stop_reason": "no_legal_tools"});
            ledger.log(ev.clone());
            if let Some(rec) = recorder.as_deref_mut() {
                let _ = rec.emit("router_stop", ev);
            }
            break;
        }

        let mut criteria = BTreeMap::new();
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

        let hist_str = if history.is_empty() {
            "(none)".to_string()
        } else {
            history.join(", ")
        };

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

        let res = decision_provider.decide(&DecisionRequest {
            model: pack.decision_model.clone(),
            input: ledger.render_for_model(),
            questions,
        })?;
        let cost = telemetry.record_decision(&pack.decision_model, &res.usage);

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

        let stop_reason = if p_done >= pack.th_stop {
            Some("goal_satisfied".to_string())
        } else if chosen_id == "stop" {
            Some("tool_stop".to_string())
        } else if chosen_id == "escalate_human" {
            escalated.push(pack.name.clone());
            Some("escalate_human".to_string())
        } else {
            None
        };

        let event = json!({
            "node": "ToolRouter",
            "step": step,
            "p_goal_done": (p_done * 1000.0).round() / 1000.0,
            "chosen_tool": chosen_id,
            "conf": (conf * 1000.0).round() / 1000.0,
            "probs": probs,
            "stop_reason": stop_reason,
            "usage": cost,
        });
        ledger.log(event.clone());
        if let Some(rec) = recorder.as_deref_mut() {
            let _ = rec.emit("router_step", event);
        }

        steps.push(RouterStep {
            step,
            p_goal_done: (p_done * 1000.0).round() / 1000.0,
            chosen_tool: chosen_id.clone(),
            conf: (conf * 1000.0).round() / 1000.0,
            stop_reason: stop_reason.clone(),
        });

        if stop_reason.is_some() {
            break;
        }

        let Some(tool) = legal.into_iter().find(|t| t.id == chosen_id) else {
            break;
        };

        visited.insert(tool.id.clone());
        history.push(tool.id.clone());
        remaining_budget -= tool.cost;
        telemetry.tool_calls += 1;

        match tool.kind {
            ToolKind::Tool | ToolKind::CodingAgent => {
                let is_agent = tool.kind == ToolKind::CodingAgent;
                if is_agent {
                    telemetry.agent_calls += 1;
                }
                let env = ledger.delegate_envelope(
                    input_id,
                    if tool.mutating { "mutating" } else { "readonly" },
                    &resolved,
                );
                let out = tool_executor.execute_with_policy(tool, &env, pack.allow_mutating)?;
                for (k, v) in &out.resolved {
                    resolved.insert(k.clone(), v.clone());
                }
                let src = format!(
                    "{}:{}",
                    tool.id,
                    if tool.mutating { "mutating" } else { "readonly" }
                );
                if let Some(text) = &out.evidence {
                    ledger.add_evidence(EvidenceItem::new(src.clone(), text.clone()).with_hint(tool.id.clone()));
                }
                if let Some(rec) = recorder.as_deref_mut() {
                    let _ = rec.emit(
                        "tool_completed",
                        json!({
                            "tool": tool.id,
                            "transport": tool.transport,
                            "is_agent": is_agent,
                            "idempotent": tool.idempotent,
                            "source": src,
                            "evidence": out.evidence,
                            "resolved": out.resolved,
                        }),
                    );
                }
            }
            ToolKind::SelfRecurse => {
                let path = tool.cascade_pack.as_deref().ok_or_else(|| {
                    ProviderError::Tool(tool.id.clone(), "missing cascade_pack path".into())
                })?;
                let sub_pack = cascade_loader(path)?;
                let sub_res = run_cascade(&sub_pack, ledger, decision_provider, frontier_provider)?;
                telemetry.merge(&sub_res.telemetry);
                let sub_summary: BTreeMap<String, String> = sub_res
                    .outcomes
                    .iter()
                    .map(|(k, v)| (k.clone(), v.final_value.clone()))
                    .collect();
                resolved.insert(tool.id.clone(), serde_json::to_value(&sub_summary).unwrap_or(Value::Null));
                let src = format!("self_recurse:{}", sub_res.pack);
                let ev_text = ledger
                    .evidence()
                    .last()
                    .map(|e| e.text.clone())
                    .unwrap_or_default();
                if let Some(rec) = recorder.as_deref_mut() {
                    let _ = rec.emit(
                        "self_recurse_completed",
                        json!({
                            "tool": tool.id,
                            "pack": sub_res.pack,
                            "source": src,
                            "evidence": ev_text,
                            "summary": sub_summary,
                            "chars_saved_pct": sub_res.chars_saved_pct,
                            "telemetry": sub_res.telemetry,
                        }),
                    );
                }
            }
            ToolKind::FrontierLlm => {
                let prompt_tmpl = tool.prompt.as_deref().unwrap_or(
                    "Synthesize a concise, grounded summary using ONLY the evidence below. Do not invent facts.",
                );
                let full_prompt = format!("{prompt_tmpl}\n\n{}", ledger.render_for_model());
                let fresp = frontier_provider.generate(&FrontierRequest {
                    model: pack.frontier_model.clone(),
                    input: full_prompt,
                    thinking_level: tool.thinking_level.clone().or_else(|| Some("low".into())),
                })?;
                let fcost = telemetry.record_frontier(&pack.frontier_model, &fresp.usage);
                resolved.insert(tool.id.clone(), Value::String(fresp.text.clone()));
                let src = format!("frontier:{}", tool.id);
                ledger.add_evidence(EvidenceItem::new(src.clone(), fresp.text.clone()).with_hint(tool.id.clone()));
                if let Some(rec) = recorder.as_deref_mut() {
                    let _ = rec.emit(
                        "frontier_completed",
                        json!({
                            "tool": tool.id,
                            "source": src,
                            "text": fresp.text,
                            "usage": fcost,
                        }),
                    );
                }
            }
            ToolKind::Stop => break,
            ToolKind::EscalateHuman => {
                escalated.push(tool.id.clone());
                break;
            }
        }
    }

    let evidence_sources = ledger.evidence().iter().map(|e| e.source.clone()).collect();
    Ok(RouterResult {
        pack: pack.name.clone(),
        tool_path: history,
        escalated,
        resolved,
        evidence_sources,
        steps,
        telemetry: telemetry.rounded(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{DecisionResponse, FrontierResponse, ToolOutput};
    use crate::session::MemorySessionStore;
    use crate::spec::ToolTransport;
    use crate::telemetry::ApiUsage;
    use std::cell::RefCell;

    fn mk_tool(id: &str, mutating: bool, cost: f64) -> ToolSpec {
        ToolSpec {
            id: id.into(),
            description: id.into(),
            kind: ToolKind::Tool,
            transport: ToolTransport::Subprocess,
            cost,
            mutating,
            idempotent: !mutating,
            repeatable: false,
            cmd: vec![],
            command: None,
            url: None,
            mcp_tool: None,
            mcp_args: None,
            mcp_mode: None,
            cwd: None,
            auth_env: None,
            prompt: None,
            timeout_s: None,
            cascade_pack: None,
            requires_tools: vec![],
            min_prior_tools: 0,
            thinking_level: None,
        }
    }

    struct MenuDec;
    impl DecisionProvider for MenuDec {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            let mut answers = BTreeMap::new();
            answers.insert("__goal_done__".into(), DecisionAnswer::Noul { noul: 0.1, confidence: 0.9 });
            if let Some(DecisionQuestion::Choice { criteria, .. }) = req.questions.get("__next_tool__") {
                assert!(!criteria.contains_key("nuke_db"));
                let pick = if criteria.contains_key("calc") { "calc" } else { "stop" };
                answers.insert(
                    "__next_tool__".into(),
                    DecisionAnswer::Choice {
                        choice: pick.into(),
                        confidence: 0.95,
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
    }
    impl ToolExecutor for AssertNoLeakExec {
        fn execute(&self, tool: &ToolSpec, env: &crate::ledger::DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
            let wire = serde_json::to_string(env).unwrap();
            assert!(!wire.contains("scratchpad"));
            self.ran.borrow_mut().push(tool.id.clone());
            Ok(ToolOutput {
                evidence: Some("shortfall=720000".into()),
                resolved: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn blocks_mutating_tool_and_supports_resume_and_replay() {
        let pack = RouterPack {
            name: "test".into(),
            goal: "check cap".into(),
            decision_model: "gemini-decision-2".into(),
            frontier_model: "gemini-4-helium".into(),
            max_steps: 4,
            budget: 10.0,
            allow_mutating: false,
            th_stop: 0.85,
            tools: vec![mk_tool("calc", false, 1.0), mk_tool("nuke_db", true, 0.1)],
        };
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("raw", "cap=0.5x"));
        let exec = AssertNoLeakExec { ran: RefCell::new(vec![]) };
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
        }

        // Offline replay reconstructs exact path with zero network/tool calls!
        let replayed = replay_router("test", store.events());
        assert_eq!(replayed.tool_path, vec!["calc".to_string()]);
        assert_eq!(replayed.telemetry.tool_calls, 1);

        // Resume skips already-completed `calc` tool!
        let exec2 = AssertNoLeakExec { ran: RefCell::new(vec![]) };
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
}
