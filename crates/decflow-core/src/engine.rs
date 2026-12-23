use crate::ledger::{EvidenceItem, ProvenanceLedger, UNABLE_TO_DETERMINE};
use crate::provider::{
    DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, ProviderError,
};
use crate::spec::{AxisSpec, DomainPackSpec};
use crate::telemetry::Telemetry;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineResult {
    pub case_id: String,
    pub pack: String,
    pub emitted_codes: Vec<String>,
    pub resolved: BTreeMap<String, String>,
    pub pending_queries: Vec<String>,
    pub escalated_to_reviewer: Vec<String>,
    pub api_calls: usize,
    pub telemetry: Telemetry,
    pub trace: Vec<Value>,
}

fn aggregate_indicators(scores: &BTreeMap<String, f64>, mode: &str) -> f64 {
    if scores.is_empty() {
        return 0.0;
    }
    let mut vals: Vec<f64> = scores.values().copied().collect();
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    match mode {
        "mean" => vals.iter().sum::<f64>() / vals.len() as f64,
        "second_highest" => vals.get(1).copied().unwrap_or(vals[0]),
        _ => vals[0],
    }
}

fn rule_matches(when: &BTreeMap<String, String>, resolved: &BTreeMap<String, String>) -> bool {
    when.iter().all(|(k, v)| resolved.get(k) == Some(v))
}

/// Declarative Schema-Expanding Recursive Decision Engine.
/// Evaluates root axes with 3-way VoI gating, expands child axes via `pack.rules`,
/// invalidates dependent dirty axes, and records real `Telemetry` + Lane-3 traces.
pub fn run_domain_pack(
    pack: &DomainPackSpec,
    case_id: &str,
    initial_evidence: &str,
    provider: &dyn DecisionProvider,
    oracle: &dyn Fn(&AxisSpec) -> String,
) -> Result<EngineResult, ProviderError> {
    pack.validate().map_err(|e| ProviderError::Protocol(format!("domain pack '{}' {e}", pack.name)))?;
    let policy = &pack.policy;
    let axes: BTreeMap<&str, &AxisSpec> = pack.axes.iter().map(|a| (a.id.as_str(), a)).collect();

    let mut ledger = ProvenanceLedger::new();
    ledger.add_evidence(EvidenceItem::new("raw_record", initial_evidence));
    let mut telemetry = Telemetry::default();

    let mut resolved: BTreeMap<String, String> = BTreeMap::new();
    let mut queried: Vec<String> = Vec::new();
    let mut abstained: BTreeSet<String> = BTreeSet::new();
    let mut escalated: Vec<String> = Vec::new();
    let mut dirty: BTreeSet<String> = pack.root_axes.iter().cloned().collect();
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut api_calls = 0usize;

    let max_iters = policy.max_tree_depth + policy.max_evidence_hops + 2;

    for step in 0..max_iters {
        let state_fp = serde_json::to_string(&(&resolved, ledger.evidence().len())).unwrap_or_default();
        if !visited.insert(state_fp) {
            break;
        }

        // Expand active axes from roots + any rule whose `when` predicates hold.
        let mut active: Vec<String> = pack.root_axes.clone();
        for rule in &pack.rules {
            if rule_matches(&rule.when, &resolved) {
                for aid in &rule.open_axes {
                    if !active.contains(aid) {
                        active.push(aid.clone());
                    }
                }
            }
        }

        let to_eval: Vec<String> = active
            .into_iter()
            .filter(|aid| !resolved.contains_key(aid))
            .filter(|aid| !queried.contains(aid))
            .filter(|aid| !escalated.contains(aid))
            .filter(|aid| dirty.contains(aid) || !abstained.contains(aid))
            .filter(|aid| axes.contains_key(aid.as_str()))
            .collect();

        if to_eval.is_empty() {
            break;
        }

        let mut questions = BTreeMap::new();
        for aid in &to_eval {
            let ax = axes[aid.as_str()];
            if ax.is_binary {
                questions.insert(
                    format!("{aid}__aff"),
                    DecisionQuestion::Noul {
                        instructions: ax
                            .affirmed_prompt
                            .clone()
                            .unwrap_or_else(|| format!("Does the record explicitly affirm {aid}?")),
                    },
                );
                questions.insert(
                    format!("{aid}__neg"),
                    DecisionQuestion::Noul {
                        instructions: ax
                            .negated_prompt
                            .clone()
                            .unwrap_or_else(|| format!("Does the record explicitly negate/rule out {aid}?")),
                    },
                );
            } else {
                questions.insert(
                    format!("{aid}__is_doc"),
                    DecisionQuestion::Noul {
                        instructions: ax
                            .is_documented_prompt
                            .clone()
                            .unwrap_or_else(|| format!("Is {aid} explicitly specified in the record?")),
                    },
                );
                questions.insert(
                    format!("{aid}__extract"),
                    DecisionQuestion::Choice {
                        instructions: ax
                            .extract_prompt
                            .clone()
                            .unwrap_or_else(|| format!("Which option for {aid} is explicitly stated?")),
                        criteria: ax.options.clone().into_iter().collect(),
                    },
                );
            }

            if (!ax.is_child_axis || !policy.parent_gates_child_axes) && !ax.indicator_prompts.is_empty() {
                for (ikey, iprompt) in &ax.indicator_prompts {
                    questions.insert(
                        format!("{aid}__ind__{ikey}"),
                        DecisionQuestion::Noul {
                            instructions: iprompt.clone(),
                        },
                    );
                }
            }
        }

        let res = provider.decide(&DecisionRequest {
            model: pack.model.clone(),
            input: ledger.render_input(),
            questions,
        })?;
        telemetry.record_decision(&pack.model, &res.usage);
        api_calls += 1;

        for aid in &to_eval {
            dirty.remove(aid);
        }

        let mut progress = false;
        let mut query_wave = Vec::new();

        for aid in &to_eval {
            let ax = axes[aid.as_str()];
            if ax.is_binary {
                let p_aff = res.answers.get(&format!("{aid}__aff")).map(|a| a.as_noul()).unwrap_or(0.0);
                let p_neg = res.answers.get(&format!("{aid}__neg")).map(|a| a.as_noul()).unwrap_or(0.0);
                if p_aff >= policy.affirmed_threshold && p_aff > p_neg {
                    resolved.insert(aid.clone(), "yes".into());
                    abstained.remove(aid);
                    if let Some(deps) = pack.dependencies.get(aid) {
                        for d in deps { dirty.insert(d.clone()); }
                    }
                    ledger.log(json!({"step": step, "axis": aid, "act": "auto_affirmed", "p_aff": p_aff, "p_neg": p_neg}));
                    progress = true;
                    continue;
                }
                if p_neg >= policy.negated_threshold && p_neg >= p_aff {
                    resolved.insert(aid.clone(), "no".into());
                    abstained.remove(aid);
                    if let Some(deps) = pack.dependencies.get(aid) {
                        for d in deps { dirty.insert(d.clone()); }
                    }
                    ledger.log(json!({"step": step, "axis": aid, "act": "auto_negated", "p_aff": p_aff, "p_neg": p_neg}));
                    progress = true;
                    continue;
                }
            } else {
                let p_doc = res.answers.get(&format!("{aid}__is_doc")).map(|a| a.as_noul()).unwrap_or(0.0);
                if p_doc >= policy.cat_doc_threshold {
                    if let Some(DecisionAnswer::Choice { choice, .. }) = res.answers.get(&format!("{aid}__extract")) {
                        resolved.insert(aid.clone(), choice.clone());
                        abstained.remove(aid);
                        if let Some(deps) = pack.dependencies.get(aid) {
                            for d in deps { dirty.insert(d.clone()); }
                        }
                        ledger.log(json!({"step": step, "axis": aid, "act": "auto_extracted", "val": choice, "p_doc": p_doc}));
                        progress = true;
                        continue;
                    }
                }
            }

            if ax.is_child_axis && policy.parent_gates_child_axes {
                query_wave.push(aid.clone());
                ledger.log(json!({"step": step, "axis": aid, "act": "query_child"}));
                continue;
            }

            let ind_scores: BTreeMap<String, f64> = ax
                .indicator_prompts
                .keys()
                .map(|k| {
                    let s = res.answers.get(&format!("{aid}__ind__{k}")).map(|a| a.as_noul()).unwrap_or(0.0);
                    (k.clone(), s)
                })
                .collect();
            let p_ind = aggregate_indicators(&ind_scores, &ax.indicator_aggregator);

            if p_ind >= policy.indicator_high {
                query_wave.push(aid.clone());
                ledger.log(json!({"step": step, "axis": aid, "act": "query_root", "p_ind": p_ind}));
            } else if p_ind >= policy.indicator_low {
                escalated.push(aid.clone());
                ledger.log(json!({"step": step, "axis": aid, "act": "escalate_reviewer", "p_ind": p_ind}));
            } else {
                abstained.insert(aid.clone());
                ledger.log(json!({"step": step, "axis": aid, "act": "abstain", "p_ind": p_ind}));
            }
        }

        for aid in query_wave {
            let ax = axes[aid.as_str()];
            let ans = oracle(ax);
            api_calls += 1;
            queried.push(aid.clone());
            if ans == UNABLE_TO_DETERMINE || ans == "not_documented" {
                resolved.insert(aid.clone(), UNABLE_TO_DETERMINE.into());
                ledger.commit_attestation(aid.clone(), UNABLE_TO_DETERMINE);
            } else {
                resolved.insert(aid.clone(), ans.clone());
                ledger.commit_attestation(aid.clone(), ans.clone());
                if let Some(deps) = pack.dependencies.get(&aid) {
                    for d in deps { dirty.insert(d.clone()); }
                }
            }
            ledger.log(json!({"step": step, "axis": aid, "act": "oracle", "val": resolved[&aid]}));
            progress = true;
        }

        if !progress {
            break;
        }
    }

    let mut codes = Vec::new();
    for rule in &pack.rules {
        if rule_matches(&rule.when, &resolved) {
            for c in &rule.emit_codes {
                if !codes.contains(c) {
                    codes.push(c.clone());
                }
            }
        }
    }

    Ok(EngineResult {
        case_id: case_id.to_string(),
        pack: pack.name.clone(),
        emitted_codes: codes,
        resolved,
        pending_queries: queried,
        escalated_to_reviewer: escalated,
        api_calls,
        telemetry: telemetry.rounded(),
        trace: ledger.trace().to_vec(),
    })
}
