use crate::chunker::{chunk_evidence_items, select_neighbor_window};
use crate::ledger::{EvidenceItem, ProvenanceLedger};
use crate::math::{normalized_entropy, permute_criteria, resolve_bipolar, top_margin};
use crate::provider::{
    DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, FrontierProvider,
    FrontierRequest, ProviderError,
};
use crate::spec::{CascadePack, CheckSpec};
use crate::telemetry::Telemetry;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub key: String,
    pub fast_value: String,
    pub final_value: String,
    pub escalated: bool,
    pub scores: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeResult {
    pub pack: String,
    pub total_checks: usize,
    pub flagged_checks: Vec<String>,
    pub bypassed_fast: bool,
    pub raw_chars: usize,
    pub sent_chars: usize,
    pub chars_saved_pct: f64,
    pub outcomes: BTreeMap<String, CheckOutcome>,
    pub telemetry: Telemetry,
    pub trace: Vec<serde_json::Value>,
}

/// Execute a declarative `CascadePack` in **1 batched fast call** + **at most 1 frontier call**.
///
/// Embodies all empirically validated defaults:
/// - `slice_min_chars = 16000` (keep full context for medium documents!)
/// - `slice_neighbor_window = 1` (preserve adjacent definitions/carve-outs on `>16k` docs!)
/// - `thinking_level = "low"` (slashes reasoning tokens without hurting structured F1!)
/// - Optional `bypass_above_chars` to skip the fast gate altogether on extreme inputs.
pub fn run_cascade(
    pack: &CascadePack,
    ledger: &mut ProvenanceLedger,
    decision_provider: &dyn DecisionProvider,
    frontier_provider: &dyn FrontierProvider,
) -> Result<CascadeResult, ProviderError> {
    let cfg = &pack.config;
    let mut telemetry = Telemetry::default();
    let raw_ev_chars = ledger.total_evidence_chars();
    let bypassed = cfg.bypass_above_chars.map(|lim| raw_ev_chars > lim).unwrap_or(false);

    let mut outcomes: BTreeMap<String, CheckOutcome> = BTreeMap::new();
    let mut flagged: Vec<String> = Vec::new();
    let mut check_map: BTreeMap<&str, &CheckSpec> = BTreeMap::new();
    for ch in &pack.checks {
        check_map.insert(ch.key(), ch);
    }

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
                    scores: BTreeMap::new(),
                },
            );
        }
    } else {
        // 1. Single-prefill coalesced batch for ALL checks (Noul, Bipolar, PermutedChoice)
        let mut questions: BTreeMap<String, DecisionQuestion> = BTreeMap::new();
        let mut perm_orders: BTreeMap<String, usize> = BTreeMap::new();
        for ch in &pack.checks {
            match ch {
                CheckSpec::Noul {
                    key, instructions, ..
                } => {
                    questions.insert(
                        key.clone(),
                        DecisionQuestion::Noul {
                            instructions: instructions.clone(),
                        },
                    );
                }
                CheckSpec::Bipolar {
                    key,
                    pos_instructions,
                    neg_instructions,
                    ..
                } => {
                    questions.insert(
                        format!("{key}__pos"),
                        DecisionQuestion::Noul {
                            instructions: pos_instructions.clone(),
                        },
                    );
                    questions.insert(
                        format!("{key}__neg"),
                        DecisionQuestion::Noul {
                            instructions: neg_instructions.clone(),
                        },
                    );
                }
                CheckSpec::PermutedChoice {
                    key,
                    instructions,
                    criteria,
                    n_orders,
                    seed,
                } => {
                    let orders = permute_criteria(criteria, *n_orders, *seed);
                    perm_orders.insert(key.clone(), orders.len());
                    for (oi, pairs) in orders.into_iter().enumerate() {
                        let cmap: BTreeMap<String, String> = pairs.into_iter().collect();
                        questions.insert(
                            format!("{key}__p{oi}"),
                            DecisionQuestion::Choice {
                                instructions: instructions.clone(),
                                criteria: cmap,
                            },
                        );
                    }
                }
            }
        }

        let req = DecisionRequest {
            model: cfg.decision_model.clone(),
            input: ledger.render_for_model(),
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
            match ch {
                CheckSpec::Noul { key, threshold, .. } => {
                    let p = res.answers.get(key).map(|a| a.as_noul()).unwrap_or(0.0);
                    let mut sc = BTreeMap::new();
                    sc.insert("p".into(), round4(p));
                    let val = if p >= *threshold { "yes" } else { "no" };
                    let esc = (p - 0.5).abs() < 0.25;
                    if esc {
                        flagged.push(key.clone());
                    }
                    outcomes.insert(
                        key.clone(),
                        CheckOutcome {
                            key: key.clone(),
                            fast_value: val.to_string(),
                            final_value: val.to_string(),
                            escalated: esc,
                            scores: sc,
                        },
                    );
                }
                CheckSpec::Bipolar {
                    key,
                    pos_label,
                    neg_label,
                    default_label,
                    th_pos,
                    th_neg,
                    ..
                } => {
                    let p_pos = res
                        .answers
                        .get(&format!("{key}__pos"))
                        .map(|a| a.as_noul())
                        .unwrap_or(0.0);
                    let p_neg = res
                        .answers
                        .get(&format!("{key}__neg"))
                        .map(|a| a.as_noul())
                        .unwrap_or(0.0);
                    let b = resolve_bipolar(
                        p_pos,
                        p_neg,
                        *th_pos,
                        *th_neg,
                        pos_label,
                        neg_label,
                        default_label,
                    );
                    let esc = b.tension >= cfg.min_tension || b.norm_entropy >= cfg.max_norm_entropy;
                    if esc {
                        flagged.push(key.clone());
                    }
                    let mut sc = BTreeMap::new();
                    sc.insert("p_pos".into(), round4(b.p_pos));
                    sc.insert("p_neg".into(), round4(b.p_neg));
                    sc.insert("tension".into(), round4(b.tension));
                    sc.insert("coverage".into(), round4(b.coverage));
                    sc.insert("norm_entropy".into(), round4(b.norm_entropy));
                    outcomes.insert(
                        key.clone(),
                        CheckOutcome {
                            key: key.clone(),
                            fast_value: b.choice.clone(),
                            final_value: b.choice,
                            escalated: esc,
                            scores: sc,
                        },
                    );
                }
                CheckSpec::PermutedChoice { key, criteria, .. } => {
                    let n = perm_orders.get(key).copied().unwrap_or(1);
                    let mut votes: BTreeMap<String, usize> = BTreeMap::new();
                    let mut prob_sums: BTreeMap<String, f64> =
                        criteria.keys().map(|k| (k.clone(), 0.0)).collect();
                    let mut conf_sum = 0.0;
                    let mut has_probs = false;

                    for oi in 0..n {
                        if let Some(DecisionAnswer::Choice {
                            choice,
                            confidence,
                            probabilities,
                        }) = res.answers.get(&format!("{key}__p{oi}"))
                        {
                            *votes.entry(choice.clone()).or_insert(0) += 1;
                            conf_sum += *confidence;
                            if !probabilities.is_empty() {
                                has_probs = true;
                                for (k, v) in probabilities {
                                    if let Some(slot) = prob_sums.get_mut(k) {
                                        *slot += *v;
                                    }
                                }
                            }
                        }
                    }

                    let (winner, margin, ne) = if has_probs {
                        let avg: BTreeMap<String, f64> =
                            prob_sums.into_iter().map(|(k, v)| (k, v / n as f64)).collect();
                        let (w, m) = top_margin(&avg);
                        (w, m, normalized_entropy(&avg))
                    } else {
                        let w = votes
                            .iter()
                            .max_by_key(|(_, c)| *c)
                            .map(|(k, _)| k.clone())
                            .unwrap_or_default();
                        let agr = votes.get(&w).copied().unwrap_or(0) as f64 / n as f64;
                        (w, conf_sum / n as f64, 1.0 - agr)
                    };
                    let agr = votes.get(&winner).copied().unwrap_or(0) as f64 / n as f64;
                    let esc = ne >= cfg.max_norm_entropy || (agr < 1.0 && margin < 0.35);
                    if esc {
                        flagged.push(key.clone());
                    }
                    let mut sc = BTreeMap::new();
                    sc.insert("conf".into(), round4(conf_sum / n as f64));
                    sc.insert("margin".into(), round4(margin));
                    sc.insert("norm_entropy".into(), round4(ne));
                    sc.insert("agreement".into(), round4(agr));
                    outcomes.insert(
                        key.clone(),
                        CheckOutcome {
                            key: key.clone(),
                            fast_value: winner.clone(),
                            final_value: winner,
                            escalated: esc,
                            scores: sc,
                        },
                    );
                }
            }
        }
    }

    // 3. Optional doc-level EV gating: skip frontier entirely if max uncertainty stays below threshold.
    if !bypassed && !flagged.is_empty() {
        if let Some(ev_th) = cfg.doc_ev_threshold {
            let max_unc = flagged
                .iter()
                .filter_map(|k| outcomes.get(k))
                .map(|o| {
                    o.scores
                        .get("norm_entropy")
                        .copied()
                        .or_else(|| o.scores.get("tension").copied())
                        .or_else(|| o.scores.get("p").map(|p| (1.0 - 2.0 * (p - 0.5).abs()).clamp(0.0, 1.0)))
                        .unwrap_or(1.0)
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
                    }
                }
                flagged.clear();
            }
        }
    }

    // 4. Batched frontier escalation (unsliced <= slice_min_chars or bypass; ±window sliced > slice_min_chars)
    let mut raw_chars = ledger.render_for_model().chars().count();
    let mut sent_chars = 0usize;

    if !flagged.is_empty() {
        let context_text = if bypassed {
            let full = ledger.render_for_model();
            raw_chars = full.chars().count();
            sent_chars = raw_chars;
            full
        } else {
            let (sliced, rc, sc) =
                slice_evidence(ledger, &flagged, &check_map, cfg, decision_provider, &mut telemetry)?;
            raw_chars = rc;
            sent_chars = sc;
            sliced
        };

        let mut hyp_lines = Vec::with_capacity(flagged.len());
        for k in &flagged {
            let desc = check_map
                .get(k.as_str())
                .map(|c| c.slice_hint())
                .unwrap_or_else(|| k.clone());
            hyp_lines.push(format!("  {}: {}", serde_json::to_string(k).unwrap(), serde_json::to_string(&desc).unwrap()));
        }
        let preamble = cfg.frontier_preamble.clone().unwrap_or_else(|| {
            "Classify each listed check strictly from the provided excerpts (respecting carve-outs, \
             exceptions, negations, and definitions). Output ONLY a valid JSON object mapping each key \
             to its exact allowed label."
                .to_string()
        });
        let allowed_desc = build_allowed_labels_block(&flagged, &check_map);
        let prompt = format!(
            "{preamble}\n\n{allowed_desc}\nEXCERPTS:\n{context_text}\n\nCHECKS:\n{{\n{}\n}}\n\nOutput ONLY valid JSON.",
            hyp_lines.join("\n")
        );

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

        if let Some(obj) = extract_json_object(&fresp.text) {
            for k in &flagged {
                if let Some(val) = obj.get(k).and_then(|v| v.as_str()) {
                    let clean = val.trim().to_string();
                    if let Some(out) = outcomes.get_mut(k) {
                        out.final_value = clean;
                    }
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
    ledger.add_evidence(EvidenceItem::new(
        format!("self_recurse:{}", pack.name),
        format!("Completed cascade '{}' ({}/{} escalated, {:.1}% chars saved):\n{}", pack.name, flagged.len(), pack.checks.len(), chars_saved_pct, summary_lines.join("\n")),
    ));

    Ok(CascadeResult {
        pack: pack.name.clone(),
        total_checks: pack.checks.len(),
        flagged_checks: flagged,
        bypassed_fast: bypassed,
        raw_chars,
        sent_chars,
        chars_saved_pct,
        outcomes,
        telemetry: telemetry.rounded(),
        trace: ledger.trace().to_vec(),
    })
}

fn slice_evidence(
    ledger: &mut ProvenanceLedger,
    flagged: &[String],
    check_map: &BTreeMap<&str, &CheckSpec>,
    cfg: &crate::spec::CascadeConfig,
    decision_provider: &dyn DecisionProvider,
    telemetry: &mut Telemetry,
) -> Result<(String, usize, usize), ProviderError> {
    let lane2 = ledger.render_lane2();
    let chunks = chunk_evidence_items(ledger.evidence(), 1000);
    let raw_ev_chars = ledger.total_evidence_chars();
    let full = ledger.render_for_model();

    if !cfg.slice_chunks || raw_ev_chars <= cfg.slice_min_chars || chunks.len() <= 3 {
        let len = full.chars().count();
        return Ok((full, len, len));
    }

    let query_desc: String = flagged
        .iter()
        .map(|k| {
            let hint = check_map
                .get(k.as_str())
                .map(|c| c.slice_hint())
                .unwrap_or_else(|| k.clone());
            format!("- {k}: {hint}")
        })
        .collect::<Vec<_>>()
        .join("\n");

    let numbered = chunks
        .iter()
        .enumerate()
        .map(|(i, (src, ch))| format!("[CHUNK {i} | source={src}]\n{ch}"))
        .collect::<Vec<_>>()
        .join("\n\n");

    let mut questions = BTreeMap::new();
    for i in 0..chunks.len() {
        questions.insert(
            format!("c{i}"),
            DecisionQuestion::Noul {
                instructions: format!(
                    "Is [CHUNK {i}] relevant evidence (including exceptions, carve-outs, definitions, \
                     negations, or cross-references) for resolving ANY of these uncertain checks?\n{query_desc}"
                ),
            },
        );
    }

    let res = decision_provider.decide(&DecisionRequest {
        model: cfg.decision_model.clone(),
        input: numbered,
        questions,
    })?;
    telemetry.record_decision(&cfg.decision_model, &res.usage);

    let scored: Vec<(f64, usize)> = (0..chunks.len())
        .map(|i| (res.answers.get(&format!("c{i}")).map(|a| a.as_noul()).unwrap_or(0.0), i))
        .collect();
    let keep = select_neighbor_window(
        &scored,
        chunks.len(),
        cfg.slice_threshold,
        cfg.max_slice_chunks,
        cfg.slice_neighbor_window,
    );

    let mut parts: Vec<String> = keep
        .into_iter()
        .map(|i| format!("[CHUNK {i} | source={}]\n{}", chunks[i].0, chunks[i].1))
        .collect();
    let lane2_extra = if lane2.is_empty() { 0 } else { lane2.chars().count() + 2 };
    if !lane2.is_empty() {
        parts.push(lane2);
    }
    let sliced = parts.join("\n\n");
    let raw_total = raw_ev_chars + lane2_extra;
    let sent_total = sliced.chars().count();
    Ok((sliced, raw_total, sent_total))
}

fn build_allowed_labels_block(flagged: &[String], check_map: &BTreeMap<&str, &CheckSpec>) -> String {
    let mut lines = Vec::new();
    for k in flagged {
        if let Some(ch) = check_map.get(k.as_str()) {
            let lbls = match ch {
                CheckSpec::Noul { .. } => "yes | no".to_string(),
                CheckSpec::Bipolar {
                    pos_label,
                    neg_label,
                    default_label,
                    ..
                } => format!("{pos_label} | {neg_label} | {default_label}"),
                CheckSpec::PermutedChoice { criteria, .. } => {
                    criteria.keys().cloned().collect::<Vec<_>>().join(" | ")
                }
            };
            lines.push(format!("- {k}: [{lbls}]"));
        }
    }
    format!("ALLOWED LABELS:\n{}\n", lines.join("\n"))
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

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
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
}
