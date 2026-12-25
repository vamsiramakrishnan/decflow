use crate::chunker::{
    chunk_evidence_items_overlap, group_chunks_balanced, select_neighbor_window,
};
use crate::facts::{apply_rules, Facts, RuleOutcome};
use crate::input::Input;
use crate::ledger::{lane1_heading, safe_source_label, wrap_by_trust, EvidenceItem, EvidenceTrust, ProvenanceLedger};
use crate::math::{normalized_entropy, permute_criteria, resolve_bipolar, round4, top_margin};
use crate::provider::{
    DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, FrontierProvider,
    FrontierRequest, ProviderError,
};
use crate::spec::{CascadePack, CheckSpec, OnDisagreement};
use crate::telemetry::Telemetry;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

/// `CheckOutcome::final_value` when the frontier was asked and gave no valid answer.
pub const UNRESOLVED: &str = "unresolved";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub key: String,
    /// The fast tier's guess. It is not an answer when the check is unresolved.
    pub fast_value: String,
    /// One of the check's allowed labels, or `UNRESOLVED`.
    pub final_value: String,
    pub escalated: bool,
    /// Why the fast tier's answer was not accepted. Present only when `escalated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_reason: Option<String>,
    /// Fast-tier measurements. `confidence` is on one 0..1 scale for every kind of check.
    pub scores: BTreeMap<String, f64>,
    /// Why there is no answer. Present only when the check is unresolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unresolved_reason: Option<String>,
}

impl CheckOutcome {
    pub fn is_unresolved(&self) -> bool {
        self.unresolved_reason.is_some()
    }

    /// The answer, or `None` if the check is unresolved.
    pub fn answer(&self) -> Option<&str> {
        (!self.is_unresolved()).then_some(self.final_value.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeResult {
    pub pack: String,
    pub total_checks: usize,
    pub flagged_checks: Vec<String>,
    /// Flagged checks the frontier did not answer with an allowed label.
    #[serde(default)]
    pub unresolved_checks: Vec<String>,
    pub bypassed_fast: bool,
    pub raw_chars: usize,
    pub sent_chars: usize,
    pub chars_saved_pct: f64,
    pub outcomes: BTreeMap<String, CheckOutcome>,
    pub telemetry: Telemetry,
    pub trace: Vec<serde_json::Value>,
}

/// Run a `CascadePack` with one batched fast call and at most one frontier call.
pub fn run_cascade(
    pack: &CascadePack,
    ledger: &mut ProvenanceLedger,
    decision_provider: &dyn DecisionProvider,
    frontier_provider: &dyn FrontierProvider,
) -> Result<CascadeResult, ProviderError> {
    let cfg = &pack.config;
    pack.validate().map_err(|e| ProviderError::Protocol(format!("pack '{}' {e}", pack.name)))?;
    let mut telemetry = Telemetry::default();
    let raw_ev_chars = ledger.total_evidence_chars();
    let bypassed = cfg.bypass_above_chars.map(|lim| raw_ev_chars > lim).unwrap_or(false);

    let mut outcomes: BTreeMap<String, CheckOutcome> = BTreeMap::new();
    let mut flagged: Vec<String> = Vec::new();
    // What was read of a text that is too long to read at once.
    let mut found = None;
    let check_map: BTreeMap<&str, &CheckSpec> = pack.checks.iter().map(|ch| (ch.key(), ch)).collect();

    if bypassed {
        for ch in &pack.checks {
            flagged.push(ch.key().to_string());
            outcomes.insert(
                ch.key().to_string(),
                CheckOutcome {
                    key: ch.key().to_string(),
                    fast_value: "bypassed".to_string(),
                    final_value: "pending".to_string(),
                    escalated: true,
                    escalation_reason: Some("document is over bypass_above_chars".to_string()),
                    scores: BTreeMap::new(),
                    unresolved_reason: None,
                },
            );
        }
    } else {
        // 1. Single-prefill coalesced batch for ALL checks (Noul, Bipolar, PermutedChoice)
        let mut questions: BTreeMap<String, DecisionQuestion> = BTreeMap::new();
        for ch in &pack.checks {
            questions.extend(fast_questions(ch));
        }
        for (i, wording) in cfg.wordings.iter().enumerate() {
            questions.extend(fast_questions(wording).into_iter().map(|(id, q)| (format!("{id}__w{i}"), q)));
        }

        if cfg.slice_chunks && !ledger.has_images() && ledger.evidence().iter().map(|e| e.text.len()).sum::<usize>() > cfg.read_bytes {
            let keys: Vec<String> = pack.checks.iter().map(|c| c.key().to_string()).collect();
            found = Some(slice_evidence(ledger, &keys, &check_map, cfg, decision_provider, &mut telemetry)?);
        }
        let req = DecisionRequest {
            model: cfg.decision_model.clone(),
            input: found.as_ref().map_or_else(|| ledger.render_input(), |(passages, ..)| Input::from(passages.clone())),
            questions,
        };
        let res = decision_provider.decide(&req)?;
        let cost = telemetry.record_decision(&cfg.decision_model, &res.usage);
        ledger.log(json!({
            "node": format!("CascadeFast({})", pack.name),
            "checks": pack.checks.len(),
            "usage": cost,
        }));

        // 2. Apply answers & select uncertain subset U
        for ch in &pack.checks {
            let key = ch.key().to_string();
            let (mut fast, split) = vote(ch, &res.answers, cfg);
            let confidence = fast.scores.get("confidence").copied().unwrap_or(0.0);
            let tension = fast.scores.get("tension").copied();
            if fast.value != UNRESOLVED {
                if let Some(rule) = cfg.escalation_policy.get(&key) {
                    fast.escalate_because = match rule {
                        crate::spec::EscalationRule::Never => None,
                        crate::spec::EscalationRule::Always => {
                            Some("escalation policy is set to always".to_string())
                        }
                        crate::spec::EscalationRule::Confidence { threshold } => {
                            (confidence < *threshold)
                                .then(|| format!("confidence {confidence:.2} is below {threshold:.2}"))
                        }
                        crate::spec::EscalationRule::Tension { threshold } => match tension {
                            Some(t) => (t >= *threshold)
                                .then(|| format!("tension {t:.2} is at or above {threshold:.2}")),
                            None => (confidence < cfg.min_confidence.get(&key).copied().unwrap_or(0.0))
                                .then(|| format!("tension unavailable; confidence {confidence:.2} fell back")),
                        },
                        crate::spec::EscalationRule::Hybrid { min_confidence, max_tension } => {
                            if tension.is_some_and(|t| t >= *max_tension) {
                                Some(format!("tension {:.2} is at or above {max_tension:.2}", tension.unwrap_or(0.0)))
                            } else if confidence < *min_confidence {
                                Some(format!("confidence {confidence:.2} is below {min_confidence:.2}"))
                            } else {
                                None
                            }
                        }
                    };
                } else if let Some(min) = cfg.min_confidence.get(&key).filter(|min| confidence < **min) {
                    fast.escalate_because
                        .get_or_insert_with(|| format!("confidence {confidence:.2} is below {min:.2}"));
                }
            }
            if split && cfg.escalation_policy.get(&key) != Some(&crate::spec::EscalationRule::Never) {
                fast.escalate_because.get_or_insert_with(|| "the wordings of the question disagree".to_string());
            }
            if fast.escalate_because.is_some() {
                flagged.push(key.clone());
            }
            outcomes.insert(
                key.clone(),
                CheckOutcome {
                    key,
                    fast_value: fast.value.clone(),
                    final_value: fast.value,
                    escalated: fast.escalate_because.is_some(),
                    escalation_reason: fast.escalate_because,
                    scores: fast.scores,
                    unresolved_reason: None,
                },
            );
        }
    }

    // 3. Optional doc-level EV gating: skip frontier entirely if max uncertainty stays below threshold.
    if !bypassed && !flagged.is_empty() {
        if let Some(ev_th) = cfg.doc_ev_threshold {
            let max_unc = flagged
                .iter()
                .filter_map(|k| outcomes.get(k).map(|o| (k, o)))
                .map(|(k, o)| {
                    let tension_only_choice = matches!(
                        check_map.get(k.as_str()),
                        Some(CheckSpec::PermutedChoice {
                            tension_pos_instructions: Some(_),
                            tension_neg_instructions: Some(_),
                            tension_only: true,
                            ..
                        })
                    );
                    if tension_only_choice {
                        o.scores.get("tension").copied().unwrap_or(1.0)
                    } else {
                        o.scores
                            .get("norm_entropy")
                            .copied()
                            .or_else(|| o.scores.get("tension").copied())
                            .or_else(|| {
                                o.scores
                                    .get("p")
                                    .map(|p| (1.0 - 2.0 * (p - 0.5).abs()).clamp(0.0, 1.0))
                            })
                            .unwrap_or(1.0)
                    }
                })
                .fold(0.0f64, f64::max);
            if max_unc < ev_th {
                ledger.log(json!({
                    "node": format!("CascadeEvSkip({})", pack.name),
                    "max_uncertainty": max_unc,
                    "doc_ev_threshold": ev_th,
                    "skipped_checks": flagged.len(),
                }));
                for k in &flagged {
                    if let Some(o) = outcomes.get_mut(k) {
                        o.escalated = false;
                        o.escalation_reason = None;
                    }
                }
                flagged.clear();
            }
        }
    }

    // 4. Batched frontier escalation (unsliced <= slice_min_chars or bypass; ±window sliced > slice_min_chars)
    let mut raw_chars = ledger.render_for_model().chars().count();
    let mut sent_chars = 0usize;

    let mut unresolved: Vec<String> = Vec::new();

    if !flagged.is_empty() {
        let (context_text, was_sliced) = if bypassed {
            sent_chars = raw_chars;
            (ledger.render_input(), false)
        } else {
            let (sliced, rc, sc, ws) = match found {
                Some(passages) => passages,
                None => slice_evidence(ledger, &flagged, &check_map, cfg, decision_provider, &mut telemetry)?,
            };
            raw_chars = rc;
            sent_chars = sc;
            // Slicing drops text no check needs. Pictures cannot be cut that way, so all are kept.
            (if ws { Input::from(sliced) } else { ledger.render_input() }, ws)
        };

        let mut hyp_lines = Vec::with_capacity(flagged.len());
        for k in &flagged {
            let desc = check_map
                .get(k.as_str())
                .map(|c| c.full_question())
                .unwrap_or_else(|| k.clone());
            hyp_lines.push(format!("  {}: {}", serde_json::to_string(k).unwrap(), serde_json::to_string(&desc).unwrap()));
        }
        let preamble = cfg.frontier_preamble.clone().unwrap_or_else(|| {
            "Classify each listed check strictly from the provided excerpts (respecting carve-outs, \
             exceptions, negations, and definitions). Output ONLY a valid JSON object mapping each key \
             to its exact allowed label."
                .to_string()
        });
        let slice_guard = if was_sliced {
            "IMPORTANT: The excerpts below are selected from a longer document (plus preamble when anchored). \
             Do NOT infer a positive label from isolated references, boilerplate, or defined terms alone; \
             only affirm a check when the excerpt unambiguously establishes it.\n\n"
        } else {
            ""
        };
        let allowed_desc = build_allowed_labels_block(&flagged, &check_map);
        let mut prompt = Input::from(format!("{preamble}\n\n{slice_guard}{allowed_desc}\nEXCERPTS:\n"));
        prompt.append(context_text);
        prompt.push_text(&format!("\n\nCHECKS:\n{{\n{}\n}}\n\nOutput ONLY valid JSON.", hyp_lines.join("\n")));

        let fresp = frontier_provider.generate(&FrontierRequest {
            model: cfg.frontier_model.clone(),
            input: prompt,
            thinking_level: cfg.thinking_level.clone(),
            provider: cfg.frontier_provider.clone(),
            base_url: cfg.frontier_url.clone(),
            auth_env: cfg.frontier_auth_env.clone(),
        })?;
        let fcost = telemetry.record_frontier(&cfg.frontier_model, &fresp.usage);
        ledger.log(json!({
            "node": format!("CascadeFrontier({})", pack.name),
            "model": cfg.frontier_model,
            "thinking_level": cfg.thinking_level,
            "flagged": flagged,
            "raw_chars": raw_chars,
            "sent_chars": sent_chars,
            "usage": fcost,
        }));

        let reply = extract_json_object(&fresp.text);
        for k in &flagged {
            let (Some(check), Some(out)) = (check_map.get(k.as_str()), outcomes.get_mut(k)) else {
                continue;
            };
            match frontier_label(check, reply.as_ref()) {
                Ok(label) => out.final_value = label,
                Err(reason) => {
                    ledger.log(json!({"node": "CascadeUnresolved", "check": k, "reason": reason}));
                    out.final_value = UNRESOLVED.to_string();
                    out.unresolved_reason = Some(reason);
                    unresolved.push(k.clone());
                }
            }
        }
    }

    let chars_saved_pct = if sent_chars > 0 && raw_chars > 0 {
        ((1.0 - (sent_chars as f64 / raw_chars as f64)) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    // Append concise summary into Lane 1 so parent ToolRouter can inspect completed results.
    let summary_lines: Vec<String> = outcomes
        .values()
        .map(|o| format!("- {}: {} (escalated={})", o.key, o.final_value, o.escalated))
        .collect();
    ledger.add_evidence(EvidenceItem::new_model_derived(
        format!("self_recurse:{}", pack.name),
        format!("Completed cascade '{}' ({}/{} escalated, {:.1}% chars saved):\n{}", pack.name, flagged.len(), pack.checks.len(), chars_saved_pct, summary_lines.join("\n")),
    ));

    Ok(CascadeResult {
        pack: pack.name.clone(),
        total_checks: pack.checks.len(),
        flagged_checks: flagged,
        unresolved_checks: unresolved,
        bypassed_fast: bypassed,
        raw_chars,
        sent_chars,
        chars_saved_pct,
        outcomes,
        telemetry: telemetry.rounded(),
        trace: ledger.trace().to_vec(),
    })
}

/// The questions one check adds to the batched fast call.
fn fast_questions(ch: &CheckSpec) -> Vec<(String, DecisionQuestion)> {
    let noul = |key: String, instructions: &str| {
        (key, DecisionQuestion::Noul { instructions: instructions.to_string() })
    };
    let mut out = Vec::new();
    match ch {
        CheckSpec::Noul { key, instructions, .. } => out.push(noul(key.clone(), instructions)),
        CheckSpec::Bipolar { key, pos_instructions, neg_instructions, .. } => {
            out.push(noul(format!("{key}__pos"), pos_instructions));
            out.push(noul(format!("{key}__neg"), neg_instructions));
        }
        CheckSpec::PermutedChoice {
            key,
            instructions,
            criteria,
            n_orders,
            seed,
            tension_pos_instructions,
            tension_neg_instructions,
            ..
        } => {
            for (oi, pairs) in permute_criteria(criteria, *n_orders, *seed).into_iter().enumerate() {
                out.push((
                    format!("{key}__p{oi}"),
                    DecisionQuestion::Choice {
                        instructions: instructions.clone(),
                        criteria: pairs.into_iter().collect(),
                    },
                ));
            }
            if let (Some(pos), Some(neg)) = (tension_pos_instructions, tension_neg_instructions) {
                out.push(noul(format!("{key}__tpos"), pos));
                out.push(noul(format!("{key}__tneg"), neg));
            }
        }
        CheckSpec::Composed { key, instructions, criteria, facts, .. } => {
            out.push((
                format!("{key}__direct"),
                DecisionQuestion::Choice {
                    instructions: instructions.clone(),
                    criteria: criteria.clone().into_iter().collect(),
                },
            ));
            out.extend(facts.iter().map(|(f, q)| noul(format!("{key}__fact_{f}"), q)));
        }
    }
    out
}

/// What the fast tier says about one check.
struct FastAnswer {
    value: String,
    escalate_because: Option<String>,
    scores: BTreeMap<String, f64>,
}

impl FastAnswer {
    /// The decision model skipped a question. That is not evidence of a "no".
    fn missing(question: &str) -> Self {
        Self {
            value: UNRESOLVED.to_string(),
            escalate_because: Some(format!("the decision model gave no usable answer to `{question}`")),
            scores: BTreeMap::from([("confidence".to_string(), 0.0)]),
        }
    }
}

fn noul_answer(answers: &BTreeMap<String, DecisionAnswer>, id: &str) -> Option<f64> {
    match answers.get(id) {
        Some(DecisionAnswer::Noul { noul, .. }) if noul.is_finite() => Some(*noul),
        _ => None,
    }
}

/// The answer most wordings of a check give, and whether any gave another. The check's own wording wins a tie.
fn vote(ch: &CheckSpec, answers: &BTreeMap<String, DecisionAnswer>, cfg: &crate::spec::CascadeConfig) -> (FastAnswer, bool) {
    let mut read = vec![read_fast_answer(ch, answers, cfg)];
    for (i, wording) in cfg.wordings.iter().enumerate().filter(|(_, w)| w.key() == ch.key()) {
        let end = format!("__w{i}");
        let own = answers.iter().filter_map(|(id, a)| Some((id.strip_suffix(&end)?.to_string(), a.clone()))).collect();
        read.push(read_fast_answer(wording, &own, cfg));
    }
    let votes = |i: usize| read.iter().filter(|r| r.value == read[i].value).count();
    let most = (0..read.len()).rev().max_by_key(|i| votes(*i)).unwrap_or(0);
    let (agree, of) = (votes(most), read.len());
    let mut fast = read.swap_remove(most);
    if of > 1 {
        fast.scores.insert("agreement".to_string(), round4(agree as f64 / of as f64));
    }
    (fast, agree < of)
}

fn read_fast_answer(
    ch: &CheckSpec,
    answers: &BTreeMap<String, DecisionAnswer>,
    cfg: &crate::spec::CascadeConfig,
) -> FastAnswer {
    let mut sc: BTreeMap<String, f64> = BTreeMap::new();
    match ch {
        CheckSpec::Noul { key, threshold, .. } => {
            let Some(p) = noul_answer(answers, key) else {
                return FastAnswer::missing(key);
            };
            let yes = p >= *threshold;
            let room = if yes { 1.0 - threshold } else { *threshold };
            sc.insert("p".into(), round4(p));
            sc.insert("confidence".into(), round4(((p - threshold).abs() / room.max(1e-9)).min(1.0)));
            FastAnswer {
                value: if yes { "yes" } else { "no" }.to_string(),
                escalate_because: (p >= cfg.noul_esc_low && p <= cfg.noul_esc_high).then(|| {
                    format!("probability {p:.2} is between {} and {}", cfg.noul_esc_low, cfg.noul_esc_high)
                }),
                scores: sc,
            }
        }
        CheckSpec::Bipolar { key, pos_label, neg_label, default_label, th_pos, th_neg, .. } => {
            let (pos_id, neg_id) = (format!("{key}__pos"), format!("{key}__neg"));
            let Some(p_pos) = noul_answer(answers, &pos_id) else {
                return FastAnswer::missing(&pos_id);
            };
            let Some(p_neg) = noul_answer(answers, &neg_id) else {
                return FastAnswer::missing(&neg_id);
            };
            let b = resolve_bipolar(p_pos, p_neg, *th_pos, *th_neg, pos_label, neg_label, default_label);
            sc.insert("p_pos".into(), round4(b.p_pos));
            sc.insert("p_neg".into(), round4(b.p_neg));
            sc.insert("tension".into(), round4(b.tension));
            sc.insert("coverage".into(), round4(b.coverage));
            sc.insert("norm_entropy".into(), round4(b.norm_entropy));
            sc.insert("confidence".into(), round4(1.0 - b.uncertainty));
            let escalate_because = if b.tension >= cfg.min_tension {
                Some(format!("evidence both ways (tension {:.2})", b.tension))
            } else if b.norm_entropy >= cfg.max_norm_entropy {
                Some(format!("answers are close to 50/50 (entropy {:.2})", b.norm_entropy))
            } else {
                None
            };
            FastAnswer { value: b.choice, escalate_because, scores: sc }
        }
        CheckSpec::PermutedChoice {
            key,
            criteria,
            tension_pos_instructions,
            tension_neg_instructions,
            tension_threshold,
            tension_only,
            n_orders,
            seed,
            ..
        } => {
            let n = permute_criteria(criteria, *n_orders, *seed).len();
            let Some(choice) = read_choice(answers, criteria, (0..n).map(|oi| format!("{key}__p{oi}"))) else {
                return FastAnswer::missing(&format!("{key}__p0"));
            };
            let ChoiceRead { winner, conf, margin, norm_entropy: ne, agreement: agr } = choice;
            sc.insert("conf".into(), round4(conf));
            sc.insert("margin".into(), round4(margin));
            sc.insert("norm_entropy".into(), round4(ne));
            sc.insert("agreement".into(), round4(agr));
            sc.insert("confidence".into(), round4((margin * agr).clamp(0.0, 1.0)));

            let mut escalate_because = None;
            let mut tension_decides = false;
            if tension_pos_instructions.is_some() && tension_neg_instructions.is_some() {
                let (pos_id, neg_id) = (format!("{key}__tpos"), format!("{key}__tneg"));
                let Some(p_pos) = noul_answer(answers, &pos_id) else {
                    return FastAnswer::missing(&pos_id);
                };
                let Some(p_neg) = noul_answer(answers, &neg_id) else {
                    return FastAnswer::missing(&neg_id);
                };
                let tension = p_pos.min(p_neg);
                sc.insert("p_pos".into(), round4(p_pos));
                sc.insert("p_neg".into(), round4(p_neg));
                sc.insert("tension".into(), round4(tension));
                sc.insert("coverage".into(), round4(p_pos.max(p_neg)));
                if tension >= tension_threshold.unwrap_or(cfg.min_tension) {
                    escalate_because = Some(format!("evidence both ways (tension {tension:.2})"));
                }
                tension_decides = *tension_only;
            }
            if escalate_because.is_none() && !tension_decides {
                if ne >= cfg.max_norm_entropy {
                    escalate_because = Some(format!("no label stands out (entropy {ne:.2})"));
                } else if agr < 1.0 && margin < 0.35 {
                    escalate_because = Some(format!("the answer changes with option order (agreement {agr:.2})"));
                }
            }
            FastAnswer { value: winner, escalate_because, scores: sc }
        }
        CheckSpec::Composed { key, criteria, facts, rules, fact_yes, fact_no, on_disagreement, .. } => {
            let mut known = Facts::new();
            // The weakest known fact limits how sure the rules can be.
            let mut facts_confidence: f64 = 1.0;
            for f in facts.keys() {
                // A skipped fact stays unknown.
                let Some(p) = noul_answer(answers, &format!("{key}__fact_{f}")) else {
                    continue;
                };
                sc.insert(format!("fact:{f}"), round4(p));
                if p >= *fact_yes || p <= *fact_no {
                    known.insert(f.clone(), p >= *fact_yes);
                    facts_confidence = facts_confidence.min((2.0 * (p - 0.5).abs()).min(1.0));
                }
            }
            let direct = read_choice(answers, criteria, std::iter::once(format!("{key}__direct")));
            let direct_label = direct.as_ref().map(|d| d.winner.clone());
            let direct_margin = direct.as_ref().map_or(0.0, |d| d.margin);
            sc.insert("direct_margin".into(), round4(direct_margin));

            let (value, escalate_because, confidence) = match apply_rules(rules, &known) {
                RuleOutcome::Settled(label) => {
                    let agrees = direct_label.as_ref() == Some(&label);
                    sc.insert("direct_agrees".into(), if agrees { 1.0 } else { 0.0 });
                    match (agrees, on_disagreement) {
                        (true, OnDisagreement::Escalate) => (label, None, facts_confidence.min(direct_margin)),
                        (_, OnDisagreement::UseRules) => (label, None, facts_confidence),
                        (false, OnDisagreement::Escalate) => {
                            let said = direct_label.as_deref().unwrap_or("nothing usable");
                            let why = format!("the rules give `{label}`, the direct answer is `{said}`");
                            (label, Some(why), 0.0)
                        }
                    }
                }
                open => {
                    let why = match open {
                        RuleOutcome::Open(f) => format!("the label still depends on: {}", f.join(", ")),
                        _ => "no rule covers these facts".to_string(),
                    };
                    (direct_label.unwrap_or_else(|| UNRESOLVED.to_string()), Some(why), 0.0)
                }
            };
            sc.insert("confidence".into(), round4(confidence));
            FastAnswer { value, escalate_because, scores: sc }
        }
    }
}

struct ChoiceRead {
    winner: String,
    conf: f64,
    margin: f64,
    norm_entropy: f64,
    agreement: f64,
}

/// Combine the answers to one choice question asked in one or more option orders.
/// Returns `None` if any order went unanswered or no allowed label was chosen.
fn read_choice(
    answers: &BTreeMap<String, DecisionAnswer>,
    criteria: &BTreeMap<String, String>,
    ids: impl Iterator<Item = String>,
) -> Option<ChoiceRead> {
    let mut votes: BTreeMap<&str, usize> = BTreeMap::new();
    let mut prob_sums: BTreeMap<String, f64> = criteria.keys().map(|k| (k.clone(), 0.0)).collect();
    let mut conf_sum = 0.0;
    let mut has_probs = false;
    let mut n = 0usize;
    for id in ids {
        let Some(DecisionAnswer::Choice { choice, confidence, probabilities }) = answers.get(&id) else {
            return None;
        };
        n += 1;
        *votes.entry(choice.as_str()).or_insert(0) += 1;
        conf_sum += *confidence;
        for (k, v) in probabilities {
            has_probs = true;
            if let Some(slot) = prob_sums.get_mut(k) {
                *slot += *v;
            }
        }
    }
    if n == 0 {
        return None;
    }
    let share = |label: &str| votes.get(label).copied().unwrap_or(0) as f64 / n as f64;
    let (winner, margin, norm_entropy) = if has_probs {
        let avg: BTreeMap<String, f64> = prob_sums.into_iter().map(|(k, v)| (k, v / n as f64)).collect();
        let (w, m) = top_margin(&avg);
        (w, m, normalized_entropy(&avg))
    } else {
        let w = votes.iter().max_by_key(|(_, c)| **c).map(|(k, _)| k.to_string())?;
        let agreement = share(&w);
        (w, conf_sum / n as f64, 1.0 - agreement)
    };
    if !criteria.contains_key(&winner) {
        return None;
    }
    let agreement = share(&winner);
    Some(ChoiceRead { winner, conf: conf_sum / n as f64, margin, norm_entropy, agreement })
}

fn slice_evidence(
    ledger: &mut ProvenanceLedger,
    flagged: &[String],
    check_map: &BTreeMap<&str, &CheckSpec>,
    cfg: &crate::spec::CascadeConfig,
    decision_provider: &dyn DecisionProvider,
    telemetry: &mut Telemetry,
) -> Result<(String, usize, usize, bool), ProviderError> {
    use std::collections::BTreeSet;

    let lane2 = ledger.render_lane2();
    // Slicing cuts items apart, so each chunk of non-trusted evidence carries its own wrapper.
    let chunks: Vec<(String, String)> = ledger
        .evidence()
        .iter()
        .flat_map(|item| {
            chunk_evidence_items_overlap(
                std::slice::from_ref(item),
                cfg.slice_chunk_chars.max(256),
                cfg.slice_overlap_chars,
            )
            .into_iter()
            .map(|(src, text)| match item.trust {
                EvidenceTrust::Trusted => (src, text),
                trust => (safe_source_label(&src), wrap_by_trust(trust, &src, &text)),
            })
        })
        .collect();
    let raw_ev_chars = ledger.total_evidence_chars();
    let full = ledger.render_for_model();

    if !cfg.slice_chunks || ledger.has_images() || raw_ev_chars <= cfg.slice_min_chars || chunks.len() <= 3 {
        let len = full.chars().count();
        return Ok((full, len, len, false));
    }

    let max_q = cfg.slice_max_questions_per_call.max(8);
    let per_check = cfg.slice_per_check && flagged.len() > 1;
    let hints: Vec<(String, String)> = flagged
        .iter()
        .map(|k| {
            let hint = check_map
                .get(k.as_str())
                .map(|c| c.slice_hint())
                .unwrap_or_else(|| k.clone());
            (k.clone(), hint)
        })
        .collect();

    // One window at a time, each as much as the decision model can read at once.
    let mut keep_chunks: BTreeSet<usize> = BTreeSet::new();
    let mut start = 0;
    while start < chunks.len() {
        let mut bytes = 0;
        let fits = chunks[start..].iter().take_while(|(_, c)| { bytes += c.len(); bytes <= cfg.read_bytes }).count();
        let end = start + fits.max(1);
        let kept = keep_sections(&chunks[start..end], &hints, per_check, max_q, cfg, decision_provider, telemetry)?;
        keep_chunks.extend(kept.into_iter().map(|i| start + i));
        start = end;
    }

    // Stage B (coarse-to-fine recursive refinement): when Stage A grouped >1 chunk per section
    // and kept >12k chars, recursively refine down to individual overlapping chunks inside the
    // selected sections — even when `keep_chunks.len() > max_q` (e.g. single-check 300k docs).
    let coarse_kept_chars: usize = keep_chunks.iter().map(|&ci| chunks[ci].1.chars().count()).sum();
    if chunks.len() > max_q && coarse_kept_chars > 12_000 && keep_chunks.len() > 4 {
        let fine_list: Vec<usize> = keep_chunks.iter().copied().collect();
        let (refined, rounds) = refine_chunks_recursive(
            fine_list,
            chunks.as_slice(),
            &hints,
            cfg,
            max_q,
            decision_provider,
            telemetry,
        )?;
        if !refined.is_empty() {
            ledger.log(json!({
                "node": "CascadeStageB",
                "candidates_in": keep_chunks.len(),
                "chunks_out": refined.len(),
                "rounds": rounds,
                "max_q": max_q,
            }));
            keep_chunks = refined;
        }
    }

    let was_sliced = keep_chunks.len() < chunks.len();
    let mut parts: Vec<String> = Vec::with_capacity(keep_chunks.len() + 3);
    if ledger.evidence().iter().any(|e| e.trust != EvidenceTrust::Trusted) {
        parts.push(lane1_heading(ledger.evidence()));
    }
    if was_sliced && cfg.slice_preamble_anchor && !keep_chunks.contains(&0) && !chunks.is_empty() {
        parts.push(format!("[DOC PREAMBLE / CHUNK 0 | source={}]\n{}", chunks[0].0, chunks[0].1));
    }
    for i in keep_chunks {
        parts.push(format!("[CHUNK {i} | source={}]\n{}", chunks[i].0, chunks[i].1));
    }
    let lane2_extra = if lane2.is_empty() { 0 } else { lane2.chars().count() + 2 };
    if !lane2.is_empty() {
        parts.push(lane2);
    }
    let sliced = parts.join("\n\n");
    let raw_total = raw_ev_chars + lane2_extra;
    let sent_total = sliced.chars().count();
    Ok((sliced, raw_total, sent_total, was_sliced))
}

/// The chunks of one window that bear on the checks, found by asking about at most `max_q` sections of it.
#[allow(clippy::too_many_arguments)]
fn keep_sections(
    chunks: &[(String, String)],
    hints: &[(String, String)],
    per_check: bool,
    max_q: usize,
    cfg: &crate::spec::CascadeConfig,
    decision_provider: &dyn DecisionProvider,
    telemetry: &mut Telemetry,
) -> Result<std::collections::BTreeSet<usize>, ProviderError> {
    use std::collections::BTreeSet;

    // Stage A: Use fine chunks directly when within budget, else group into balanced
    // full-text sections, with nothing truncated.
    let groups: Vec<(Vec<usize>, String)> = if chunks.len() <= max_q {
        chunks
            .iter()
            .enumerate()
            .map(|(i, (src, ch))| (vec![i], format!("[CHUNK {i} | source={src}]\n{ch}")))
            .collect()
    } else {
        group_chunks_balanced(chunks, max_q)
    };
    let coarse_input = groups
        .iter()
        .enumerate()
        .map(|(gi, (_, txt))| format!("[SEC {gi}]\n{txt}"))
        .collect::<Vec<_>>()
        .join("\n\n");

    let keep_groups: BTreeSet<usize> = if per_check {
        let k_quota = cfg.slice_per_check_k.max(1);
        let checks_per_batch = (64 / groups.len().max(1)).max(1);
        let mut selected = BTreeSet::new();
        for batch in hints.chunks(checks_per_batch) {
            let mut questions = BTreeMap::new();
            for (bi, (ckey, chint)) in batch.iter().enumerate() {
                for gi in 0..groups.len() {
                    questions.insert(
                        format!("k{bi}_g{gi}"),
                        DecisionQuestion::Noul {
                            instructions: format!(
                                "Does [SEC {gi}] contain evidence (including exceptions, carve-outs, \
                                 definitions, negations, or cross-references) relevant to check `{ckey}`: {chint}?"
                            ),
                        },
                    );
                }
            }
            let res = decision_provider.decide(&DecisionRequest {
                model: cfg.decision_model.clone(),
                input: coarse_input.clone().into(),
                questions,
            })?;
            telemetry.record_decision(&cfg.decision_model, &res.usage);

            for (bi, _) in batch.iter().enumerate() {
                let mut scored: Vec<(f64, usize)> = (0..groups.len())
                    .map(|gi| {
                        let p = res
                            .answers
                            .get(&format!("k{bi}_g{gi}"))
                            .map(|a| a.as_noul())
                            .unwrap_or(0.0);
                        (p, gi)
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut took = 0usize;
                for (p, gi) in &scored {
                    if *p >= cfg.slice_threshold && took < k_quota {
                        selected.insert(*gi);
                        took += 1;
                    }
                }
                if took == 0 {
                    if let Some(&(_, best_gi)) = scored.first() {
                        selected.insert(best_gi);
                    }
                }
            }
        }
        // Expand each selected group by ±neighbor_window (for fine direct mode, preserves carve-outs).
        let mut expanded = BTreeSet::new();
        let w = if chunks.len() <= max_q {
            cfg.slice_neighbor_window
        } else {
            0
        };
        for gi in selected {
            let lo = gi.saturating_sub(w);
            let hi = (gi + w + 1).min(groups.len());
            for idx in lo..hi {
                expanded.insert(idx);
            }
        }
        expanded
    } else {
        let query_desc: String = hints
            .iter()
            .map(|(k, h)| format!("- {k}: {h}"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut questions = BTreeMap::new();
        for gi in 0..groups.len() {
            questions.insert(
                format!("c{gi}"),
                DecisionQuestion::Noul {
                    instructions: format!(
                        "Is [SEC {gi}] relevant evidence (including exceptions, carve-outs, definitions, \
                         negations, or cross-references) for resolving ANY of these uncertain checks?\n{query_desc}"
                    ),
                },
            );
        }
        let res = decision_provider.decide(&DecisionRequest {
            model: cfg.decision_model.clone(),
            input: coarse_input.into(),
            questions,
        })?;
        telemetry.record_decision(&cfg.decision_model, &res.usage);

        let scored: Vec<(f64, usize)> = (0..groups.len())
            .map(|gi| (res.answers.get(&format!("c{gi}")).map(|a| a.as_noul()).unwrap_or(0.0), gi))
            .collect();
        select_neighbor_window(
            &scored,
            groups.len(),
            cfg.slice_threshold,
            cfg.max_slice_chunks,
            cfg.slice_neighbor_window,
        )
        .into_iter()
        .collect()
    };

    Ok(keep_groups.iter().flat_map(|gi| groups[*gi].0.iter().copied()).collect())
}

/// Recursively refine candidate chunk indices via balanced fine-chunk tournament batching.
///
/// Guarantees:
/// - Zero silent truncation: every candidate chunk is scored in balanced batches `<= max_q`.
/// - Per-check quota preservation: each check keeps up to `slice_per_check_k` clearing hits
///   per batch (plus a global top-1 fallback across all batches when none clears threshold).
/// - Shared-prefill cross-batch calibration: when multiple batches return more than `k_quota`
///   winners for a check and total winners fit inside `max_q`, runs one calibrated pass over
///   all winners together before expanding `±slice_neighbor_window` ONCE at the end.
/// - Strict termination: bounded depth (`4`) and stops immediately if a round does not shrink.
fn refine_chunks_recursive(
    mut candidates: Vec<usize>,
    chunks: &[(String, String)],
    hints: &[(String, String)],
    cfg: &crate::spec::CascadeConfig,
    max_q: usize,
    decision_provider: &dyn DecisionProvider,
    telemetry: &mut Telemetry,
) -> Result<(std::collections::BTreeSet<usize>, usize), ProviderError> {
    use std::collections::BTreeSet;

    let k_quota = cfg.slice_per_check_k.max(1);
    let mut rounds = 0usize;
    let mut final_seeds: BTreeSet<usize> = BTreeSet::new();

    for _depth in 0..4 {
        let total_chars: usize = candidates.iter().map(|&ci| chunks[ci].1.chars().count()).sum();
        if candidates.len() <= 4 || total_chars <= 12_000 {
            final_seeds = candidates.into_iter().collect();
            break;
        }
        rounds += 1;
        if candidates.len() <= max_q {
            final_seeds = score_fine_batch(&candidates, chunks, hints, cfg, k_quota, decision_provider, telemetry)?;
            break;
        }

        let n_batches = candidates.len().div_ceil(max_q);
        let batch_size = candidates.len().div_ceil(n_batches);
        let mut per_check_hits: Vec<Vec<usize>> = vec![Vec::new(); hints.len()];
        let mut per_check_best: Vec<Option<(f64, usize)>> = vec![None; hints.len()];

        for batch_cids in candidates.chunks(batch_size) {
            let (batch_hits, batch_best) = score_fine_batch_raw(
                batch_cids,
                chunks,
                hints,
                cfg,
                k_quota,
                decision_provider,
                telemetry,
            )?;
            for hi in 0..hints.len() {
                per_check_hits[hi].extend(batch_hits[hi].iter().copied());
                if let Some((bp, bci)) = batch_best[hi] {
                    match per_check_best[hi] {
                        Some((prev_p, _)) if prev_p >= bp => {}
                        _ => per_check_best[hi] = Some((bp, bci)),
                    }
                }
            }
        }

        let mut next_set = BTreeSet::new();
        let mut needs_cross_batch_rank = false;
        for hi in 0..hints.len() {
            if per_check_hits[hi].is_empty() {
                if let Some((_, best_ci)) = per_check_best[hi] {
                    next_set.insert(best_ci);
                }
            } else {
                let unique: BTreeSet<usize> = per_check_hits[hi].iter().copied().collect();
                if unique.len() > k_quota {
                    needs_cross_batch_rank = true;
                }
                next_set.extend(unique);
            }
        }

        if next_set.is_empty() {
            final_seeds = candidates.into_iter().collect();
            break;
        }
        if next_set.len() >= candidates.len() {
            // Non-shrinking guard: stop recursion without dropping evidence.
            final_seeds = next_set;
            break;
        }
        let next_vec: Vec<usize> = next_set.iter().copied().collect();
        if next_vec.len() <= max_q {
            if needs_cross_batch_rank {
                rounds += 1;
                final_seeds = score_fine_batch(
                    &next_vec,
                    chunks,
                    hints,
                    cfg,
                    k_quota,
                    decision_provider,
                    telemetry,
                )?;
            } else {
                final_seeds = next_set;
            }
            break;
        }
        candidates = next_vec;
        final_seeds = next_set;
    }

    let mut expanded = BTreeSet::new();
    for s in final_seeds {
        let lo = s.saturating_sub(cfg.slice_neighbor_window);
        let hi = (s + cfg.slice_neighbor_window + 1).min(chunks.len());
        for idx in lo..hi {
            expanded.insert(idx);
        }
    }
    Ok((expanded, rounds))
}

#[allow(clippy::type_complexity)]
fn score_fine_batch_raw(
    fine_list: &[usize],
    chunks: &[(String, String)],
    hints: &[(String, String)],
    cfg: &crate::spec::CascadeConfig,
    k_quota: usize,
    decision_provider: &dyn DecisionProvider,
    telemetry: &mut Telemetry,
) -> Result<(Vec<Vec<usize>>, Vec<Option<(f64, usize)>>), ProviderError> {
    let fine_input = fine_list
        .iter()
        .map(|&ci| format!("[CHUNK {ci} | source={}]\n{}", chunks[ci].0, chunks[ci].1))
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut all_hits: Vec<Vec<usize>> = Vec::with_capacity(hints.len());
    let mut all_best: Vec<Option<(f64, usize)>> = Vec::with_capacity(hints.len());
    let checks_per_batch = (64 / fine_list.len().max(1)).max(1);
    for batch in hints.chunks(checks_per_batch) {
        let mut questions = BTreeMap::new();
        for (bi, (ckey, chint)) in batch.iter().enumerate() {
            for &ci in fine_list {
                questions.insert(
                    format!("f{bi}_c{ci}"),
                    DecisionQuestion::Noul {
                        instructions: format!(
                            "Is [CHUNK {ci}] directly relevant evidence (or carve-out/definition) \
                             for check `{ckey}`: {chint}?"
                        ),
                    },
                );
            }
        }
        let res = decision_provider.decide(&DecisionRequest {
            model: cfg.decision_model.clone(),
            input: fine_input.clone().into(),
            questions,
        })?;
        telemetry.record_decision(&cfg.decision_model, &res.usage);

        for (bi, _) in batch.iter().enumerate() {
            let mut scored: Vec<(f64, usize)> = fine_list
                .iter()
                .map(|&ci| {
                    let p = res
                        .answers
                        .get(&format!("f{bi}_c{ci}"))
                        .map(|a| a.as_noul())
                        .unwrap_or(0.0);
                    (p, ci)
                })
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let hits: Vec<usize> = scored
                .iter()
                .filter(|(p, _)| *p >= cfg.slice_threshold)
                .take(k_quota)
                .map(|(_, ci)| *ci)
                .collect();
            all_hits.push(hits);
            all_best.push(scored.first().copied());
        }
    }
    Ok((all_hits, all_best))
}

fn score_fine_batch(
    fine_list: &[usize],
    chunks: &[(String, String)],
    hints: &[(String, String)],
    cfg: &crate::spec::CascadeConfig,
    k_quota: usize,
    decision_provider: &dyn DecisionProvider,
    telemetry: &mut Telemetry,
) -> Result<std::collections::BTreeSet<usize>, ProviderError> {
    let (hits, best) = score_fine_batch_raw(
        fine_list,
        chunks,
        hints,
        cfg,
        k_quota,
        decision_provider,
        telemetry,
    )?;
    let mut seeds = std::collections::BTreeSet::new();
    for hi in 0..hints.len() {
        if hits[hi].is_empty() {
            if let Some((_, best_ci)) = best[hi] {
                seeds.insert(best_ci);
            }
        } else {
            seeds.extend(hits[hi].iter().copied());
        }
    }
    Ok(seeds)
}

fn build_allowed_labels_block(flagged: &[String], check_map: &BTreeMap<&str, &CheckSpec>) -> String {
    let mut lines = Vec::new();
    for k in flagged {
        if let Some(ch) = check_map.get(k.as_str()) {
            let lbls = ch.allowed_labels().join(" | ");
            lines.push(format!("- {k}: [{lbls}]"));
        }
    }
    format!("ALLOWED LABELS:\n{}\n", lines.join("\n"))
}

/// The allowed label the frontier gave for `check`, in the pack's own spelling, or why there
/// is none. Case and surrounding spaces are ignored if that leaves exactly one match.
fn frontier_label(
    check: &CheckSpec,
    reply: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<String, String> {
    let reply = reply.ok_or("frontier reply was not a JSON object")?;
    let value = reply.get(check.key()).ok_or("frontier reply omitted this check")?;
    let given = value.as_str().ok_or("frontier value was not a string label")?.trim();
    let labels: std::collections::BTreeSet<&str> = check.allowed_labels().into_iter().collect();
    if labels.contains(given) {
        return Ok(given.to_string());
    }
    let mut close = labels.iter().filter(|l| l.trim().to_lowercase() == given.to_lowercase());
    match (close.next(), close.next()) {
        (Some(label), None) => Ok(label.to_string()),
        _ => Err(format!(
            "frontier label {:?} is not allowed",
            given.chars().take(80).collect::<String>()
        )),
    }
}

pub fn extract_json_object(raw: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end <= start {
        return None;
    }
    let slice = &raw[start..=end];
    serde_json::from_str::<serde_json::Value>(slice)
        .ok()
        .and_then(|v| v.as_object().cloned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{DecisionResponse, FrontierResponse};
    use crate::spec::CascadeConfig;
    use crate::telemetry::ApiUsage;
    use std::cell::RefCell;

    struct FakeDec {
        calls: RefCell<usize>,
    }
    impl DecisionProvider for FakeDec {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            *self.calls.borrow_mut() += 1;
            let mut answers = BTreeMap::new();
            for k in req.questions.keys() {
                if k.ends_with("__pos") {
                    answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.55, confidence: 0.55 });
                } else if k.ends_with("__neg") {
                    answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.45, confidence: 0.55 });
                } else if k.starts_with('c') {
                    let hit = k == "c5";
                    answers.insert(k.clone(), DecisionAnswer::Noul { noul: if hit { 0.9 } else { 0.05 }, confidence: 0.9 });
                } else {
                    answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.95, confidence: 0.95 });
                }
            }
            Ok(DecisionResponse {
                answers,
                usage: ApiUsage { total_input_tokens: 500, ..Default::default() },
            })
        }
    }
    #[test]
    fn a_text_too_long_to_read_at_once_is_searched_in_full() {
        /// Knows the word, and refuses more than it can read.
        struct Reader(usize, RefCell<usize>);
        impl DecisionProvider for Reader {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                *self.1.borrow_mut() += 1;
                let text = req.input.text();
                assert!(text.len() < self.0, "{}", text.len());
                let part = |q: &DecisionQuestion| {
                    let DecisionQuestion::Noul { instructions } = q else { return text.to_string() };
                    let Some(name) = instructions.split_once('[').and_then(|(_, r)| r.split_once(']')).map(|(n, _)| n) else { return text.to_string() };
                    let from = text.find(&format!("[{name}")).unwrap();
                    let kind = &name[..name.find(' ').unwrap()];
                    let len = text[from + 1..].find(&format!("\n\n[{kind} ")).unwrap_or(text.len() - from - 1);
                    text[from..from + 1 + len].to_string()
                };
                let answers = req.questions.iter().map(|(k, q)| (k.clone(), DecisionAnswer::Noul { noul: if part(q).contains("lemon soup") { 0.97 } else { 0.03 }, confidence: 0.9 }));
                Ok(DecisionResponse { answers: answers.collect(), usage: ApiUsage::default() })
            }
        }
        let ask = CheckSpec::Noul { key: "soup".into(), instructions: "Is there soup?".into(), threshold: 0.5 };
        let pack = CascadePack { name: "p".into(), description: String::new(), config: CascadeConfig::default(), checks: vec![ask] };
        let run = |soup: bool| {
            let mut lines = vec!["Nothing of note is said in this line, though it is not short."; 40_000];
            lines[31_000] = if soup { "On Thursdays there is lemon soup." } else { lines[0] };
            let mut ledger = ProvenanceLedger::new();
            ledger.add_evidence(EvidenceItem::new("long", lines.join("\n")));
            let reader = Reader(pack.config.read_bytes * 11 / 10, RefCell::new(0));
            let answer = run_cascade(&pack, &mut ledger, &reader, &FakeFront).unwrap().outcomes["soup"].final_value.clone();
            (answer, reader.1.into_inner())
        };
        let (answer, calls) = run(true);
        assert!(answer == "yes" && calls < 60, "{answer} {calls}");
        assert_eq!(run(false).0, "no");
    }

    #[test]
    fn wordings_vote_in_one_call_and_a_split_is_escalated() {
        let ask = |key: &str| CheckSpec::Noul { key: key.into(), instructions: "q".into(), threshold: 0.5 };
        let pack = |keys: &[&str]| {
            let mut pack = CascadePack { name: "p".into(), description: String::new(), config: CascadeConfig::default(), checks: vec![ask("a")] };
            pack.config.wordings = keys.iter().map(|k| ask(k)).collect();
            pack
        };
        let says = |own: f64, others: [f64; 2]| {
            let noul = |noul| DecisionAnswer::Noul { noul, confidence: 0.9 };
            let answers = BTreeMap::from([("a".to_string(), noul(own)), ("a__w0".to_string(), noul(others[0])), ("a__w1".to_string(), noul(others[1]))]);
            let pack = pack(&["a", "a"]);
            let (fast, split) = vote(&pack.checks[0], &answers, &pack.config);
            (fast.value, split, fast.scores["agreement"])
        };
        assert_eq!(says(0.9, [0.9, 0.9]), ("yes".to_string(), false, 1.0));
        assert_eq!(says(0.9, [0.1, 0.1]), ("no".to_string(), true, 0.6667));
        assert!(pack(&["a"]).validate().is_ok() && pack(&["b"]).validate().unwrap_err().contains("wording for 'b'"));

        // A check with one wording against it is tied: its own answer stands, and it is passed on.
        struct Torn;
        impl DecisionProvider for Torn {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                assert_eq!(req.questions.len(), 2);
                let answers = req.questions.keys().map(|k| (k.clone(), DecisionAnswer::Noul { noul: if k == "a" { 0.99 } else { 0.01 }, confidence: 0.99 })).collect();
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        let run = |pack: &CascadePack| {
            let mut ledger = ProvenanceLedger::new();
            run_cascade(pack, &mut ledger, &Torn, &FakeFront).unwrap().outcomes["a"].clone()
        };
        let mut torn = pack(&["a"]);
        let out = run(&torn);
        assert!(out.fast_value == "yes" && out.escalation_reason.unwrap().contains("wordings"));
        torn.config.escalation_policy.insert("a".into(), crate::spec::EscalationRule::Never);
        assert!(!run(&torn).escalated);
    }

    struct FakeFront;
    impl FrontierProvider for FakeFront {
        fn generate(&self, _req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
            Ok(FrontierResponse {
                text: r#"{"survival":"entailment"}"#.to_string(),
                usage: ApiUsage { total_input_tokens: 300, total_output_tokens: 10, total_thought_tokens: 50, total_cached_tokens: 0 },
                model: "gemini-4-helium".into(),
            })
        }
    }

    #[test]
    fn coalesces_fast_pass_and_preserves_lane2_with_window_slicing() {
        let mut ledger = ProvenanceLedger::new();
        // >16k chars triggers semantic + neighbor window slicing
        let long_doc = (0..30).map(|i| format!("Section {i}: {}\n", "clause text ".repeat(55))).collect::<Vec<_>>().join("\n\n");
        ledger.add_evidence(EvidenceItem::new("nda", long_doc));
        ledger.commit_attestation("reviewed_by_counsel", "yes");
        let pack = CascadePack {
            name: "test".into(),
            description: String::new(),
            config: CascadeConfig {
                slice_min_chars: 16000,
                slice_neighbor_window: 1,
                ..Default::default()
            },
            checks: vec![
                CheckSpec::Bipolar {
                    key: "survival".into(),
                    pos_instructions: "entails survival?".into(),
                    neg_instructions: "contradicts survival?".into(),
                    pos_label: "entailment".into(),
                    neg_label: "contradiction".into(),
                    default_label: "not_mentioned".into(),
                    th_pos: 0.4,
                    th_neg: 0.7,
                    hint: None,
                },
                CheckSpec::Noul {
                    key: "simple".into(),
                    instructions: "is simple?".into(),
                    threshold: 0.5,
                },
            ],
        };
        let dec = FakeDec { calls: RefCell::new(0) };
        let res = run_cascade(&pack, &mut ledger, &dec, &FakeFront).unwrap();
        // 1 batched fast call + 1 chunk-relevance slice call = 2 total decision calls!
        assert_eq!(*dec.calls.borrow(), 2);
        assert_eq!(res.flagged_checks, vec!["survival".to_string()]);
        assert_eq!(res.outcomes["survival"].final_value, "entailment");
        assert!(res.chars_saved_pct > 50.0);
        assert_eq!(res.telemetry.frontier_calls, 1);
    }

    #[test]
    fn per_check_slicing_preserves_rare_check_and_anchors_preamble() {
        struct RareCheckDec;
        impl DecisionProvider for RareCheckDec {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                let mut answers = BTreeMap::new();
                for k in req.questions.keys() {
                    if k == "common" || k == "rare" {
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.50, confidence: 0.50 });
                    } else if k.starts_with("k0_g") {
                        // Common check scores high on early sections 1..=6
                        let idx: usize = k[4..].parse().unwrap_or(0);
                        let p = if (1..=6).contains(&idx) { 0.90 } else { 0.05 };
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: p, confidence: 0.90 });
                    } else if k.starts_with("k1_g") {
                        // Rare check scores 0.60 ONLY on section 20
                        let idx: usize = k[4..].parse().unwrap_or(0);
                        let p = if idx == 20 { 0.60 } else { 0.02 };
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: p, confidence: 0.90 });
                    } else {
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.10, confidence: 0.90 });
                    }
                }
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        struct CaptureFront { seen: RefCell<String> }
        impl FrontierProvider for CaptureFront {
            fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
                *self.seen.borrow_mut() = req.input.text();
                Ok(FrontierResponse {
                    text: r#"{"common":"yes","rare":"yes"}"#.into(),
                    usage: ApiUsage::default(),
                    model: "gemini-4-helium".into(),
                })
            }
        }

        let mut ledger = ProvenanceLedger::new();
        let long_doc = (0..25)
            .map(|i| {
                if i == 0 {
                    format!("PREAMBLE_ANCHOR_XYZ master services agreement {}", "header ".repeat(110))
                } else if i == 20 {
                    format!("RARE_NEEDLE_SEC_20 special carve-out {}", "terms ".repeat(110))
                } else {
                    format!("Section {i} boilerplate {}", "clause ".repeat(110))
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        ledger.add_evidence(EvidenceItem::new("msa", long_doc));

        let pack = CascadePack {
            name: "rare_test".into(),
            description: String::new(),
            config: CascadeConfig {
                slice_min_chars: 8000,
                slice_per_check: true,
                slice_per_check_k: 1,
                slice_chunk_chars: 850,
                slice_overlap_chars: 0,
                slice_neighbor_window: 0,
                slice_preamble_anchor: true,
                ..Default::default()
            },
            checks: vec![
                CheckSpec::Noul { key: "common".into(), instructions: "common?".into(), threshold: 0.5 },
                CheckSpec::Noul { key: "rare".into(), instructions: "rare?".into(), threshold: 0.5 },
            ],
        };
        let front = CaptureFront { seen: RefCell::new(String::new()) };
        let res = run_cascade(&pack, &mut ledger, &RareCheckDec, &front).unwrap();
        let seen = front.seen.borrow();
        assert!(seen.contains("PREAMBLE_ANCHOR_XYZ"), "chunk 0 preamble must be anchored!");
        assert!(seen.contains("RARE_NEEDLE_SEC_20"), "rare check section must not be starved!");
        assert!(seen.contains("selected from a longer document"), "partial-excerpt framing guard must be present!");
        assert_eq!(res.outcomes["rare"].final_value, "yes");
    }

    #[test]
    fn tension_aware_permuted_choice_suppresses_entropy_and_escalates_on_conflict() {
        struct ChoiceTensionDec {
            p_pos: f64,
            p_neg: f64,
        }
        impl DecisionProvider for ChoiceTensionDec {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                let mut answers = BTreeMap::new();
                for k in req.questions.keys() {
                    if k.ends_with("__tpos") {
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: self.p_pos, confidence: 0.9 });
                    } else if k.ends_with("__tneg") {
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: self.p_neg, confidence: 0.9 });
                    } else {
                        // High entropy (~0.99), tiny margin (0.06) simulating genuinely ambiguous label "C"
                        let mut probs = BTreeMap::new();
                        probs.insert("A".into(), 0.32);
                        probs.insert("B".into(), 0.30);
                        probs.insert("C".into(), 0.38);
                        answers.insert(
                            k.clone(),
                            DecisionAnswer::Choice {
                                choice: "C".into(),
                                confidence: 0.38,
                                probabilities: probs,
                            },
                        );
                    }
                }
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        struct OverrideFront;
        impl FrontierProvider for OverrideFront {
            fn generate(&self, _req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
                Ok(FrontierResponse {
                    text: r#"{"verdict":"A"}"#.into(),
                    usage: ApiUsage::default(),
                    model: "gemini-4-helium".into(),
                })
            }
        }

        let mut criteria = BTreeMap::new();
        criteria.insert("A".into(), "Covered".into());
        criteria.insert("B".into(), "Not covered".into());
        criteria.insert("C".into(), "Ambiguous".into());
        let mk_pack = |doc_ev: Option<f64>| CascadePack {
            name: "ins_tension".into(),
            description: String::new(),
            config: CascadeConfig {
                max_norm_entropy: 0.50,
                min_tension: 0.25,
                doc_ev_threshold: doc_ev,
                ..Default::default()
            },
            checks: vec![CheckSpec::PermutedChoice {
                key: "verdict".into(),
                instructions: "Is claim covered?".into(),
                criteria: criteria.clone(),
                n_orders: 1,
                seed: 7,
                tension_pos_instructions: Some("Evidence supports coverage?".into()),
                tension_neg_instructions: Some("Evidence supports exclusion?".into()),
                tension_threshold: Some(0.20),
                tension_only: true,
            }],
        };

        // 1. High entropy, low tension -> stays on fast tier ("C"), zero frontier calls!
        let mut l1 = ProvenanceLedger::new();
        l1.add_evidence(EvidenceItem::new("policy", "ambiguous wording"));
        let r1 = run_cascade(&mk_pack(None), &mut l1, &ChoiceTensionDec { p_pos: 0.05, p_neg: 0.02 }, &OverrideFront).unwrap();
        assert!(r1.flagged_checks.is_empty());
        assert_eq!(r1.outcomes["verdict"].final_value, "C");
        assert_eq!(r1.outcomes["verdict"].scores["tension"], 0.02);
        assert_eq!(r1.telemetry.frontier_calls, 0);

        // 2. High entropy, high tension (0.38 >= 0.20) -> escalates to frontier ("A")!
        let mut l2 = ProvenanceLedger::new();
        l2.add_evidence(EvidenceItem::new("policy", "conflicting clauses"));
        let r2 = run_cascade(&mk_pack(None), &mut l2, &ChoiceTensionDec { p_pos: 0.42, p_neg: 0.38 }, &OverrideFront).unwrap();
        assert_eq!(r2.flagged_checks, vec!["verdict".to_string()]);
        assert_eq!(r2.outcomes["verdict"].final_value, "A");
        assert_eq!(r2.telemetry.frontier_calls, 1);

        // 3. doc_ev_threshold uses tension (0.22 < 0.25), NOT norm_entropy (0.99)!
        let mut l3 = ProvenanceLedger::new();
        l3.add_evidence(EvidenceItem::new("policy", "mild conflict"));
        let r3 = run_cascade(&mk_pack(Some(0.25)), &mut l3, &ChoiceTensionDec { p_pos: 0.30, p_neg: 0.22 }, &OverrideFront).unwrap();
        assert!(r3.flagged_checks.is_empty());
        assert_eq!(r3.outcomes["verdict"].final_value, "C");
        assert_eq!(r3.telemetry.frontier_calls, 0);
    }

    #[test]
    fn permuted_choice_rejects_half_configured_tension_probe() {
        let mut criteria = BTreeMap::new();
        criteria.insert("A".into(), "Yes".into());
        criteria.insert("B".into(), "No".into());
        let pack = CascadePack {
            name: "bad".into(),
            description: String::new(),
            config: CascadeConfig::default(),
            checks: vec![CheckSpec::PermutedChoice {
                key: "q".into(),
                instructions: "pick".into(),
                criteria,
                n_orders: 1,
                seed: 1,
                tension_pos_instructions: Some("pos?".into()),
                tension_neg_instructions: None,
                tension_threshold: None,
                tension_only: true,
            }],
        };
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("doc", "hello"));
        let err = run_cascade(&pack, &mut ledger, &FakeDec { calls: RefCell::new(0) }, &FakeFront).unwrap_err();
        assert!(err.to_string().contains("tension_pos_instructions"));
    }

    #[test]
    fn recursive_stage_b_refines_over_budget_candidates_and_rescues_batch2_needle() {
        struct StageBDec {
            stage_b_calls: RefCell<usize>,
        }
        impl DecisionProvider for StageBDec {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                let mut answers = BTreeMap::new();
                for k in req.questions.keys() {
                    if k == "audit" {
                        // Uncertain -> triggers slicing
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.50, confidence: 0.50 });
                    } else if let Some(rest) = k.strip_prefix('c') {
                        // Stage A: keep ~20 sections (indices 10..=29 => 60 fine chunks > max_q=40!)
                        let gi: usize = rest.parse().unwrap_or(0);
                        let p = if (15..=34).contains(&gi) { 0.80 } else { 0.01 };
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: p, confidence: 0.9 });
                    } else if let Some(rest) = k.strip_prefix("f0_c") {
                        // Stage B fine scoring: 2 weak hits in batch 1 (chunks 46, 52),
                        // 2 weak hits in batch 2 (chunks 78, 82), and true needle at chunk 95!
                        *self.stage_b_calls.borrow_mut() += 0; // counted below
                        let ci: usize = rest.parse().unwrap_or(0);
                        let p = match ci {
                            95 => 0.98,
                            46 => 0.30,
                            52 => 0.25,
                            78 => 0.22,
                            82 => 0.21,
                            _ => 0.02,
                        };
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: p, confidence: 0.9 });
                    } else {
                        answers.insert(k.clone(), DecisionAnswer::Noul { noul: 0.02, confidence: 0.9 });
                    }
                }
                if req.questions.keys().any(|k| k.starts_with("f0_c")) {
                    *self.stage_b_calls.borrow_mut() += 1;
                }
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        struct CaptureFront {
            seen: RefCell<String>,
        }
        impl FrontierProvider for CaptureFront {
            fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
                *self.seen.borrow_mut() = req.input.text();
                Ok(FrontierResponse {
                    text: r#"{"audit":"yes"}"#.into(),
                    usage: ApiUsage::default(),
                    model: "gemini-4-helium".into(),
                })
            }
        }

        let mut ledger = ProvenanceLedger::new();
        let long_doc = (0..120)
            .map(|i| {
                if i == 0 {
                    format!("PREAMBLE_ANCHOR_0 agreement {}", "header ".repeat(110))
                } else if i == 95 {
                    format!("NEEDLE_CHUNK_95 explicit audit rights {}", "terms ".repeat(110))
                } else {
                    format!("Chunk_{i} filler {}", "boilerplate ".repeat(65))
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        ledger.add_evidence(EvidenceItem::new("contract", long_doc));

        let pack = CascadePack {
            name: "stage_b_test".into(),
            description: String::new(),
            config: CascadeConfig {
                slice_min_chars: 10_000,
                slice_chunk_chars: 850,
                slice_overlap_chars: 0,
                slice_max_questions_per_call: 40,
                slice_per_check_k: 2,
                slice_neighbor_window: 1,
                max_slice_chunks: 25,
                slice_preamble_anchor: true,
                ..Default::default()
            },
            checks: vec![CheckSpec::Noul {
                key: "audit".into(),
                instructions: "Has audit rights?".into(),
                threshold: 0.5,
            }],
        };

        let dec = StageBDec { stage_b_calls: RefCell::new(0) };
        let front = CaptureFront { seen: RefCell::new(String::new()) };
        let res = run_cascade(&pack, &mut ledger, &dec, &front).unwrap();
        let seen = front.seen.borrow();
        assert!(*dec.stage_b_calls.borrow() >= 3, "expected 2 tournament batches + 1 calibrated cross-batch pass");
        assert!(seen.contains("PREAMBLE_ANCHOR_0"), "chunk 0 preamble must stay anchored!");
        assert!(seen.contains("NEEDLE_CHUNK_95"), "batch-2 needle must survive recursive Stage-B tournament!");
        assert!(res.chars_saved_pct > 85.0, "expected >85% chars saved, got {}", res.chars_saved_pct);
        assert!(res.trace.iter().any(|ev| ev.get("node").and_then(|v| v.as_str()) == Some("CascadeStageB")));
    }

    #[test]
    fn recursive_stage_b_terminates_when_candidates_do_not_shrink() {
        struct AllHighDec;
        impl DecisionProvider for AllHighDec {
            fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
                let answers = req
                    .questions
                    .keys()
                    .map(|k| (k.clone(), DecisionAnswer::Noul { noul: 0.90, confidence: 0.90 }))
                    .collect();
                Ok(DecisionResponse { answers, usage: ApiUsage::default() })
            }
        }
        let chunks: Vec<(String, String)> = (0..10)
            .map(|i| ("doc".into(), format!("Chunk {i} {}", "text ".repeat(300))))
            .collect();
        let cands: Vec<usize> = (0..10).collect();
        let hints = vec![("k".into(), "hint".into())];
        let cfg = CascadeConfig {
            slice_per_check_k: 10,
            slice_neighbor_window: 0,
            ..Default::default()
        };
        let mut tel = Telemetry::default();
        let (out, rounds) = refine_chunks_recursive(cands, &chunks, &hints, &cfg, 8, &AllHighDec, &mut tel).unwrap();
        assert_eq!(rounds, 1);
        assert_eq!(out.len(), 10);
    }
}
