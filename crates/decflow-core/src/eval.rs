use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassStats {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfusionSummary {
    pub n: usize,
    pub accuracy: f64,
    pub macro_f1: f64,
    pub per_class: BTreeMap<String, ClassStats>,
}

pub fn confusion_summary(golds: &[String], preds: &[String], labels: &[&str]) -> ConfusionSummary {
    let n = golds.len().min(preds.len());
    let correct = golds.iter().zip(preds.iter()).filter(|(g, p)| g == p).count();
    let mut per_class = BTreeMap::new();
    let mut f1_sum = 0.0;

    for &lbl in labels {
        let mut tp = 0;
        let mut fp = 0;
        let mut fn_count = 0;
        for (g, p) in golds.iter().zip(preds.iter()) {
            match (g == lbl, p == lbl) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_count += 1,
                (false, false) => {}
            }
        }
        let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
        let rec = if tp + fn_count > 0 { tp as f64 / (tp + fn_count) as f64 } else { 0.0 };
        let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        f1_sum += f1;
        per_class.insert(
            lbl.to_string(),
            ClassStats {
                precision: (prec * 1000.0).round() / 1000.0,
                recall: (rec * 1000.0).round() / 1000.0,
                f1: (f1 * 1000.0).round() / 1000.0,
                tp,
                fp,
                fn_count,
            },
        );
    }

    let macro_f1 = if labels.is_empty() { 0.0 } else { f1_sum / labels.len() as f64 };
    ConfusionSummary {
        n,
        accuracy: if n > 0 { ((correct as f64 / n as f64) * 1000.0).round() / 1000.0 } else { 0.0 },
        macro_f1: (macro_f1 * 1000.0).round() / 1000.0,
        per_class,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapResult {
    pub point_a: f64,
    pub point_b: f64,
    pub diff: f64,
    pub ci_95: [f64; 2],
    pub p_a_gt_b: f64,
    pub n_resamples: usize,
    pub clustered: bool,
}

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Deterministic (optionally document-clustered) paired bootstrap 95% CI on macro-F1.
pub fn paired_bootstrap_macro_f1(
    golds: &[String],
    preds_a: &[String],
    preds_b: &[String],
    labels: &[&str],
    groups: Option<&[String]>,
    n_resamples: usize,
    seed: u64,
) -> BootstrapResult {
    let point_a = confusion_summary(golds, preds_a, labels).macro_f1;
    let point_b = confusion_summary(golds, preds_b, labels).macro_f1;
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

    let clusters: Vec<Vec<usize>> = if let Some(gs) = groups {
        let mut by_g: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, g) in gs.iter().enumerate() {
            by_g.entry(g.as_str()).or_default().push(i);
        }
        by_g.into_values().collect()
    } else {
        (0..golds.len()).map(|i| vec![i]).collect()
    };

    let m = clusters.len();
    let mut diffs = Vec::with_capacity(n_resamples);
    let mut a_gt_b = 0usize;

    for _ in 0..n_resamples {
        let mut g_s = Vec::with_capacity(golds.len());
        let mut a_s = Vec::with_capacity(golds.len());
        let mut b_s = Vec::with_capacity(golds.len());
        for _ in 0..m {
            let idx = (next_u64(&mut state) as usize) % m;
            for &row in &clusters[idx] {
                g_s.push(golds[row].clone());
                a_s.push(preds_a[row].clone());
                b_s.push(preds_b[row].clone());
            }
        }
        let sa = confusion_summary(&g_s, &a_s, labels).macro_f1;
        let sb = confusion_summary(&g_s, &b_s, labels).macro_f1;
        let d = sa - sb;
        if d > 0.0 {
            a_gt_b += 1;
        }
        diffs.push(d);
    }
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = diffs.get((0.025 * n_resamples as f64) as usize).copied().unwrap_or(0.0);
    let hi = diffs
        .get(((0.975 * n_resamples as f64) as usize).min(n_resamples.saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);

    BootstrapResult {
        point_a: (point_a * 10000.0).round() / 10000.0,
        point_b: (point_b * 10000.0).round() / 10000.0,
        diff: ((point_a - point_b) * 10000.0).round() / 10000.0,
        ci_95: [(lo * 10000.0).round() / 10000.0, (hi * 10000.0).round() / 10000.0],
        p_a_gt_b: ((a_gt_b as f64 / n_resamples.max(1) as f64) * 1000.0).round() / 1000.0,
        n_resamples,
        clustered: groups.is_some(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationPoint {
    pub threshold: f64,
    pub coverage: f64,
    pub selective_risk: f64,
    pub accuracy: f64,
    pub f1: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub n: usize,
    pub best_f1_threshold: f64,
    pub best_f1: f64,
    pub recommended_doc_ev_threshold: f64,
    pub risk_coverage_curve: Vec<CalibrationPoint>,
}

/// Sweep thresholds on `(gold_positive, prob)` pairs to compute a risk-coverage curve,
/// optimal F1 threshold, and a conservative uncertainty margin (`|p - 0.5|`) for doc-level EV gating.
pub fn calibrate_binary_thresholds(records: &[(bool, f64)], steps: usize) -> CalibrationReport {
    let n = records.len();
    let n_steps = steps.max(4);
    let mut curve = Vec::with_capacity(n_steps + 1);
    let mut best_th = 0.5;
    let mut best_f1 = -1.0;

    for i in 0..=n_steps {
        let th = i as f64 / n_steps as f64;
        let (mut tp, mut fp, mut fn_c, mut tn) = (0usize, 0usize, 0usize, 0usize);
        for &(gold, p) in records {
            let pred = p >= th;
            match (gold, pred) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_c += 1,
                (false, false) => tn += 1,
            }
        }
        let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
        let rec = if tp + fn_c > 0 { tp as f64 / (tp + fn_c) as f64 } else { 0.0 };
        let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        let acc = if n > 0 { (tp + tn) as f64 / n as f64 } else { 0.0 };
        if f1 > best_f1 {
            best_f1 = f1;
            best_th = th;
        }
        curve.push(CalibrationPoint {
            threshold: (th * 1000.0).round() / 1000.0,
            coverage: 1.0,
            selective_risk: ((1.0 - acc) * 10000.0).round() / 10000.0,
            accuracy: (acc * 10000.0).round() / 10000.0,
            f1: (f1 * 10000.0).round() / 10000.0,
        });
    }

    // Estimate lowest uncertainty (1 - 2*|p - best_th|) where error rate first reaches >= 10%.
    let mut ranked: Vec<(f64, bool)> = records
        .iter()
        .map(|&(gold, p)| {
            let unc = (1.0 - 2.0 * (p - best_th).abs()).clamp(0.0, 1.0);
            let err = (p >= best_th) != gold;
            (unc, err)
        })
        .collect();
    ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut rec_ev = 0.0;
    for (idx, (unc, err)) in ranked.iter().enumerate() {
        if *err && idx >= ranked.len() / 20 {
            rec_ev = (unc * 1000.0).round() / 1000.0;
            break;
        }
    }

    CalibrationReport {
        n,
        best_f1_threshold: (best_th * 1000.0).round() / 1000.0,
        best_f1: (best_f1.max(0.0) * 10000.0).round() / 10000.0,
        recommended_doc_ev_threshold: rec_ev,
        risk_coverage_curve: curve,
    }
}

/// One-sided upper confidence bound on an error rate, given `errors` in `n` trials
/// (Clopper-Pearson). With no errors in 300 trials the 95% bound is just under 1%.
pub fn error_upper_bound(errors: usize, n: usize, alpha: f64) -> f64 {
    if errors >= n {
        return 1.0;
    }
    // Probability of seeing at most `errors` errors if the true rate were p.
    let at_most = |p: f64| {
        let odds = (p / (1.0 - p)).ln();
        let mut ln_term = n as f64 * (1.0 - p).ln();
        let mut sum = ln_term.exp();
        for i in 1..=errors {
            ln_term += ((n - i + 1) as f64 / i as f64).ln() + odds;
            sum += ln_term.exp();
        }
        sum
    };
    let (mut lo, mut hi) = (errors as f64 / n as f64, 1.0 - 1e-12);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if at_most(mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// One fast answer that could be accepted automatically.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredDecision {
    /// Document the decision came from. Decisions on one document are not independent.
    pub group: String,
    pub confidence: f64,
    pub wrong: bool,
    /// The pack already escalates this one, whatever the threshold.
    pub escalated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThresholdChoice {
    /// Lowest confidence that meets the error target, or `None` if the data cannot show it.
    pub min_confidence: Option<f64>,
    /// Share of all decisions accepted at that confidence.
    pub automatic_share: f64,
    /// Documents with an accepted decision, and how many of them had a wrong one.
    pub documents: usize,
    pub documents_with_errors: usize,
    /// Upper bound on the error rate at that confidence.
    pub error_upper_bound: f64,
    /// Documents with no errors needed before the target can be shown at all.
    pub documents_needed: usize,
}

const CONFIDENCE_LEVELS: [f64; 6] = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9];

/// Choose the lowest confidence threshold whose error rate is shown to be under `target`, with
/// overall error probability `alpha`. The bound is shared between the thresholds tried, so
/// trying several does not weaken it. Counts documents, not decisions.
pub fn choose_min_confidence(decisions: &[ScoredDecision], target: f64, alpha: f64) -> ThresholdChoice {
    let alpha = alpha / CONFIDENCE_LEVELS.len() as f64;
    let needed = (alpha.ln() / (1.0 - target.clamp(1e-6, 1.0 - 1e-6)).ln()).ceil() as usize;
    for level in CONFIDENCE_LEVELS {
        let accepted: Vec<&ScoredDecision> =
            decisions.iter().filter(|d| !d.escalated && d.confidence >= level).collect();
        let mut documents: BTreeMap<&str, bool> = BTreeMap::new();
        for d in &accepted {
            *documents.entry(&d.group).or_default() |= d.wrong;
        }
        let errors = documents.values().filter(|wrong| **wrong).count();
        let bound = error_upper_bound(errors, documents.len(), alpha);
        if !documents.is_empty() && bound <= target {
            return ThresholdChoice {
                min_confidence: Some(level),
                automatic_share: round4(accepted.len() as f64 / decisions.len() as f64),
                documents: documents.len(),
                documents_with_errors: errors,
                error_upper_bound: round4(bound),
                documents_needed: needed,
            };
        }
    }
    ThresholdChoice {
        min_confidence: None,
        automatic_share: 0.0,
        documents: decisions.iter().map(|d| &d.group).collect::<std::collections::BTreeSet<_>>().len(),
        documents_with_errors: 0,
        error_upper_bound: 1.0,
        documents_needed: needed,
    }
}

const TENSION_LEVELS: [f64; 8] = [1.1, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensionChoice {
    /// Highest tension threshold whose automatic answers stay under the target error bound,
    /// or `None` if no tension threshold meets the target.
    pub max_tension: Option<f64>,
    pub automatic_share: f64,
    pub documents: usize,
    pub documents_with_errors: usize,
    pub error_upper_bound: f64,
    pub documents_needed: usize,
}

/// One fast decision paired with optional bipolar tension and optional frontier error outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct TradeoffDecision {
    pub group: String,
    pub confidence: f64,
    pub tension: Option<f64>,
    pub fast_wrong: bool,
    pub frontier_wrong: Option<bool>,
    pub escalated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyChoice {
    pub rule: crate::spec::EscalationRule,
    /// Why this rule was chosen (`target_error`, `cost_ratio_cv`, `max_escalation`, or `fallback`).
    pub objective: String,
    pub automatic_share: f64,
    pub escalation_rate: f64,
    pub expected_error_rate: f64,
    /// Expected loss = error_rate + cost_ratio * escalation_rate (when cost_ratio is supplied).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_loss: Option<f64>,
    /// Held-out fold loss (2-fold document-grouped CV) verifying the choice generalizes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_loss: Option<f64>,
    /// Upper error bound on automatic documents (when selected by target_error).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_upper_bound: Option<f64>,
}

/// Choose the highest bipolar tension threshold (fewest escalations) whose automatic answers
/// meet `target` with overall error probability `alpha`, counting documents rather than rows.
pub fn choose_tension_threshold(
    decisions: &[TradeoffDecision],
    target: f64,
    alpha: f64,
) -> TensionChoice {
    let alpha = alpha / TENSION_LEVELS.len() as f64;
    let needed = (alpha.ln() / (1.0 - target.clamp(1e-6, 1.0 - 1e-6)).ln()).ceil() as usize;
    let have_tension = decisions.iter().any(|d| d.tension.is_some());
    if !have_tension || decisions.is_empty() {
        return TensionChoice {
            max_tension: None,
            automatic_share: 0.0,
            documents: decisions.iter().map(|d| &d.group).collect::<std::collections::BTreeSet<_>>().len(),
            documents_with_errors: 0,
            error_upper_bound: 1.0,
            documents_needed: needed,
        };
    }
    for level in TENSION_LEVELS {
        let accepted: Vec<&TradeoffDecision> = decisions
            .iter()
            .filter(|d| !d.escalated && d.tension.is_some_and(|t| t < level))
            .collect();
        let mut documents: BTreeMap<&str, bool> = BTreeMap::new();
        for d in &accepted {
            *documents.entry(&d.group).or_default() |= d.fast_wrong;
        }
        let errors = documents.values().filter(|wrong| **wrong).count();
        let bound = error_upper_bound(errors, documents.len(), alpha);
        if !documents.is_empty() && bound <= target {
            return TensionChoice {
                max_tension: Some(level),
                automatic_share: round4(accepted.len() as f64 / decisions.len() as f64),
                documents: documents.len(),
                documents_with_errors: errors,
                error_upper_bound: round4(bound),
                documents_needed: needed,
            };
        }
    }
    TensionChoice {
        max_tension: None,
        automatic_share: 0.0,
        documents: decisions.iter().map(|d| &d.group).collect::<std::collections::BTreeSet<_>>().len(),
        documents_with_errors: 0,
        error_upper_bound: 1.0,
        documents_needed: needed,
    }
}

fn rule_escalates(rule: &crate::spec::EscalationRule, d: &TradeoffDecision) -> bool {
    match rule {
        crate::spec::EscalationRule::Never => false,
        crate::spec::EscalationRule::Always => true,
        crate::spec::EscalationRule::Confidence { threshold } => d.confidence < *threshold,
        crate::spec::EscalationRule::Tension { threshold } => {
            d.tension.is_some_and(|t| t >= *threshold)
        }
        crate::spec::EscalationRule::Hybrid { min_confidence, max_tension } => {
            d.confidence < *min_confidence || d.tension.is_some_and(|t| t >= *max_tension)
        }
    }
}

fn eval_rule_on(
    rule: &crate::spec::EscalationRule,
    rows: &[&TradeoffDecision],
    cost_ratio: f64,
) -> (f64, f64, f64) {
    if rows.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut esc = 0usize;
    let mut errs = 0usize;
    for d in rows {
        let do_esc = rule_escalates(rule, d);
        if do_esc {
            esc += 1;
            let wrong = d.frontier_wrong.unwrap_or(d.fast_wrong);
            if wrong {
                errs += 1;
            }
        } else if d.fast_wrong {
            errs += 1;
        }
    }
    let n = rows.len() as f64;
    let err_rate = errs as f64 / n;
    let esc_rate = esc as f64 / n;
    let loss = err_rate + cost_ratio * esc_rate;
    (err_rate, esc_rate, loss)
}

fn candidate_rules(has_tension: bool) -> Vec<crate::spec::EscalationRule> {
    use crate::spec::EscalationRule;
    let mut rules = vec![EscalationRule::Never, EscalationRule::Always];
    for c in [0.30, 0.50, 0.70, 0.80, 0.90] {
        rules.push(EscalationRule::Confidence { threshold: c });
    }
    if has_tension {
        for t in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40] {
            rules.push(EscalationRule::Tension { threshold: t });
        }
        for c in [0.30, 0.50] {
            for t in [0.20, 0.30] {
                rules.push(EscalationRule::Hybrid { min_confidence: c, max_tension: t });
            }
        }
    }
    rules
}

/// Adaptively choose both escalation signal (`never`, `always`, `confidence`, `tension`, `hybrid`)
/// and threshold from labelled decisions to match the caller's stated trade-off:
/// - `cost_ratio = Some(c_frontier / c_error)`: minimizes expected loss `error_rate + cost_ratio * esc_rate`
///   via deterministic 2-fold document-grouped cross-validation (never overfits to one split).
/// - `target_error = Some(t)`: compares confidence vs tension Clopper-Pearson bounds and picks the
///   feasible rule with the lowest escalation rate.
/// - `max_escalation = Some(m)`: picks the feasible rule within escalation budget `m` with lowest error rate.
pub fn choose_escalation_policy(
    decisions: &[TradeoffDecision],
    target_error: Option<f64>,
    cost_ratio: Option<f64>,
    max_escalation: Option<f64>,
    alpha: f64,
) -> PolicyChoice {
    use crate::spec::EscalationRule;
    let all_refs: Vec<&TradeoffDecision> = decisions.iter().collect();
    let has_tension = decisions.iter().any(|d| d.tension.is_some());
    if decisions.is_empty() {
        return PolicyChoice {
            rule: EscalationRule::Always,
            objective: "empty".into(),
            automatic_share: 0.0,
            escalation_rate: 1.0,
            expected_error_rate: 0.0,
            expected_loss: None,
            cv_loss: None,
            error_upper_bound: Some(1.0),
        };
    }

    if let Some(cr) = cost_ratio {
        let cr = cr.max(0.0);
        let rules = candidate_rules(has_tension);
        // Deterministic 2-fold split grouped by document so thresholds cannot overfit.
        let mut groups: Vec<&str> = decisions.iter().map(|d| d.group.as_str()).collect();
        groups.sort();
        groups.dedup();
        let fold_a_groups: std::collections::BTreeSet<&str> = groups
            .iter()
            .copied()
            .filter(|g| (crate::hash::sha256(g.as_bytes())[0] & 1) == 0)
            .collect();
        let fold_a: Vec<&TradeoffDecision> = all_refs.iter().copied().filter(|d| fold_a_groups.contains(d.group.as_str())).collect();
        let fold_b: Vec<&TradeoffDecision> = all_refs.iter().copied().filter(|d| !fold_a_groups.contains(d.group.as_str())).collect();

        let pick_best = |subset: &[&TradeoffDecision]| -> &EscalationRule {
            rules
                .iter()
                .min_by(|r1, r2| {
                    let (_, e1, l1) = eval_rule_on(r1, subset, cr);
                    let (_, e2, l2) = eval_rule_on(r2, subset, cr);
                    l1.partial_cmp(&l2)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| e1.partial_cmp(&e2).unwrap_or(std::cmp::Ordering::Equal))
                })
                .unwrap_or(&rules[0])
        };

        let cv_loss = if !fold_a.is_empty() && !fold_b.is_empty() {
            let best_for_b = pick_best(&fold_a);
            let best_for_a = pick_best(&fold_b);
            let (_, _, loss_b) = eval_rule_on(best_for_b, &fold_b, cr);
            let (_, _, loss_a) = eval_rule_on(best_for_a, &fold_a, cr);
            let w_a = fold_a.len() as f64 / decisions.len() as f64;
            let w_b = fold_b.len() as f64 / decisions.len() as f64;
            Some(round4(w_a * loss_a + w_b * loss_b))
        } else {
            None
        };

        let chosen = pick_best(&all_refs).clone();
        let (_err_rate, _esc_rate, loss) = eval_rule_on(&chosen, &all_refs, cr);
        // Require CV-checked improvement over Never only when folds exist; otherwise use in-sample loss.
        let (_, _, never_loss) = eval_rule_on(&EscalationRule::Never, &all_refs, cr);
        let final_rule = if cv_loss.is_some_and(|cv| cv > never_loss + 1e-9) {
            EscalationRule::Never
        } else if loss > never_loss + 1e-9 {
            EscalationRule::Never
        } else {
            chosen
        };
        let (ferr, fesc, floss) = eval_rule_on(&final_rule, &all_refs, cr);
        return PolicyChoice {
            rule: final_rule,
            objective: "cost_ratio_cv".into(),
            automatic_share: round4(1.0 - fesc),
            escalation_rate: round4(fesc),
            expected_error_rate: round4(ferr),
            expected_loss: Some(round4(floss)),
            cv_loss,
            error_upper_bound: None,
        };
    }

    if let Some(budget) = max_escalation {
        let budget = budget.clamp(0.0, 1.0);
        let rules = candidate_rules(has_tension);
        let mut best: Option<(EscalationRule, f64, f64)> = None;
        for r in rules {
            let (err, esc, _) = eval_rule_on(&r, &all_refs, 0.0);
            if esc <= budget + 1e-9 {
                let better = match &best {
                    None => true,
                    Some((_, berr, besc)) => err < *berr - 1e-9 || ((err - *berr).abs() <= 1e-9 && esc < *besc),
                };
                if better {
                    best = Some((r, err, esc));
                }
            }
        }
        let (rule, err, esc) = best.unwrap_or((EscalationRule::Never, eval_rule_on(&EscalationRule::Never, &all_refs, 0.0).0, 0.0));
        return PolicyChoice {
            rule,
            objective: "max_escalation".into(),
            automatic_share: round4(1.0 - esc),
            escalation_rate: round4(esc),
            expected_error_rate: round4(err),
            expected_loss: None,
            cv_loss: None,
            error_upper_bound: None,
        };
    }

    if let Some(target) = target_error {
        let scored: Vec<ScoredDecision> = decisions
            .iter()
            .map(|d| ScoredDecision {
                group: d.group.clone(),
                confidence: d.confidence,
                wrong: d.fast_wrong,
                escalated: d.escalated,
            })
            .collect();
        // Split alpha across both confidence and tension families when tension is present.
        let family_alpha = if has_tension { alpha / 2.0 } else { alpha };
        let cc = choose_min_confidence(&scored, target, family_alpha);
        let tc = if has_tension {
            Some(choose_tension_threshold(decisions, target, family_alpha))
        } else {
            None
        };
        let conf_opt = cc.min_confidence.map(|lvl| {
            let rule = if lvl <= 0.0 { EscalationRule::Never } else { EscalationRule::Confidence { threshold: lvl } };
            (rule, cc.automatic_share, cc.error_upper_bound)
        });
        let tens_opt = tc.and_then(|t| {
            t.max_tension.map(|lvl| {
                let rule = if lvl > 1.0 { EscalationRule::Never } else { EscalationRule::Tension { threshold: lvl } };
                (rule, t.automatic_share, t.error_upper_bound)
            })
        });
        let winner = match (conf_opt, tens_opt) {
            (Some(c), Some(t)) => {
                if t.1 > c.1 { t } else { c }
            }
            (Some(c), None) => c,
            (None, Some(t)) => t,
            (None, None) => (EscalationRule::Always, 0.0, 1.0),
        };
        let (err, esc, _) = eval_rule_on(&winner.0, &all_refs, 0.0);
        return PolicyChoice {
            rule: winner.0,
            objective: "target_error".into(),
            automatic_share: round4(winner.1),
            escalation_rate: round4(esc),
            expected_error_rate: round4(err),
            expected_loss: None,
            cv_loss: None,
            error_upper_bound: Some(round4(winner.2)),
        };
    }

    let (err, _, _) = eval_rule_on(&EscalationRule::Never, &all_refs, 0.0);
    PolicyChoice {
        rule: EscalationRule::Never,
        objective: "default".into(),
        automatic_share: 1.0,
        escalation_rate: 0.0,
        expected_error_rate: round4(err),
        expected_loss: None,
        cv_loss: None,
        error_upper_bound: None,
    }
}

/// One point on a ToolRouter precondition-threshold trade-off curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreconditionCurvePoint {
    pub threshold: f64,
    pub overall_accuracy: f64,
    pub valid_tool_accuracy: f64,
    pub abstain_accuracy: f64,
    pub abstained: usize,
}

/// Evaluate how changing `precondition_threshold` trades off valid-tool recall against
/// abstention precision using `(gold_tool, stage1_tool, min_precond_score)` records with zero
/// extra model calls. `abstain_label` identifies cases where abstaining is expected (e.g. `NONE_RELEVANT`).
pub fn sweep_precondition_thresholds(
    rows: &[(String, String, Option<f64>)],
    abstain_label: &str,
) -> (f64, Vec<PreconditionCurvePoint>) {
    let levels = [0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01];
    let mut curve = Vec::with_capacity(levels.len());
    let mut best_th = 0.50;
    let mut best_acc = -1.0;
    for th in levels {
        let (mut ok, mut v_ok, mut v_n, mut a_ok, mut a_n, mut abst) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        for (gold, s1, min_p) in rows {
            let pred = if s1 == abstain_label || min_p.is_some_and(|p| p < th) {
                abst += 1;
                abstain_label
            } else {
                s1.as_str()
            };
            let right = pred == gold;
            if right {
                ok += 1;
            }
            if gold == abstain_label {
                a_n += 1;
                if right { a_ok += 1; }
            } else {
                v_n += 1;
                if right { v_ok += 1; }
            }
        }
        let n = rows.len().max(1) as f64;
        let acc = ok as f64 / n;
        if acc > best_acc + 1e-9 || ((acc - best_acc).abs() <= 1e-9 && th < best_th) {
            best_acc = acc;
            best_th = th;
        }
        curve.push(PreconditionCurvePoint {
            threshold: th,
            overall_accuracy: round4(acc),
            valid_tool_accuracy: round4(if v_n > 0 { v_ok as f64 / v_n as f64 } else { 0.0 }),
            abstain_accuracy: round4(if a_n > 0 { a_ok as f64 / a_n as f64 } else { 0.0 }),
            abstained: abst,
        });
    }
    (best_th, curve)
}

/// Exact one-sided sign test: the chance of at least `better` improvements among
/// `better + worse` changed documents if the change made no difference.
pub fn sign_test_p(better: usize, worse: usize) -> f64 {
    let n = better + worse;
    let mut ln_term = -(n as f64) * std::f64::consts::LN_2;
    let mut p = if better == 0 { ln_term.exp() } else { 0.0 };
    for i in 1..=n {
        ln_term += ((n - i + 1) as f64 / i as f64).ln();
        if i >= better {
            p += ln_term.exp();
        }
    }
    p.min(1.0)
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_bound_matches_known_values() {
        let close = |a: f64, b: f64| (a - b).abs() < 5e-4;
        assert!(close(error_upper_bound(0, 300, 0.05), 0.0099));
        assert!(close(error_upper_bound(0, 10, 0.05), 0.2589));
        assert!(close(error_upper_bound(3, 100, 0.05), 0.0757));
        assert!(close(error_upper_bound(50, 5000, 0.05), 0.0127));
        assert_eq!(error_upper_bound(0, 0, 0.05), 1.0);
        assert_eq!(error_upper_bound(4, 4, 0.05), 1.0);
    }

    #[test]
    fn sign_test_matches_known_values() {
        assert_eq!(sign_test_p(0, 0), 1.0);
        assert!((sign_test_p(5, 0) - 0.03125).abs() < 1e-12);
        assert!((sign_test_p(8, 1) - 10.0 / 512.0).abs() < 1e-12);
        assert!(sign_test_p(1, 8) > 0.99);
    }

    fn decisions(n: usize, confidence: f64, wrong: bool, tag: &str) -> Vec<ScoredDecision> {
        (0..n)
            .map(|i| ScoredDecision { group: format!("{tag}{i}"), confidence, wrong, escalated: false })
            .collect()
    }

    #[test]
    fn picks_the_lowest_confidence_that_meets_the_target() {
        let mut d = decisions(200, 0.95, false, "sure");
        d.extend(decisions(20, 0.6, true, "shaky"));
        let c = choose_min_confidence(&d, 0.05, 0.05);
        assert_eq!(c.min_confidence, Some(0.7), "0.7 is the first level above the shaky ones");
        assert_eq!((c.documents, c.documents_with_errors), (200, 0));
        assert!((c.automatic_share - 200.0 / 220.0).abs() < 1e-4);
        assert!(c.error_upper_bound <= 0.05);
    }

    #[test]
    fn too_little_data_gives_no_threshold_and_says_how_much_is_needed() {
        let c = choose_min_confidence(&decisions(50, 1.0, false, "d"), 0.05, 0.05);
        assert_eq!((c.min_confidence, c.documents_needed), (None, 94));
        assert!(choose_min_confidence(&decisions(94, 1.0, false, "d"), 0.05, 0.05).min_confidence.is_some());
    }

    #[test]
    fn many_decisions_on_one_document_count_once_and_escalated_ones_do_not_count() {
        let mut same = decisions(500, 1.0, false, "d");
        same.iter_mut().for_each(|d| d.group = "one".into());
        assert_eq!(choose_min_confidence(&same, 0.05, 0.05).min_confidence, None);
        let mut escalated = decisions(500, 1.0, false, "d");
        escalated.iter_mut().for_each(|d| d.escalated = true);
        assert_eq!(choose_min_confidence(&escalated, 0.05, 0.05).min_confidence, None);
    }

    #[test]
    fn calibrates_threshold_and_ev_margin() {
        let recs = vec![
            (false, 0.05),
            (false, 0.12),
            (false, 0.30),
            (true, 0.45),
            (true, 0.72),
            (true, 0.94),
        ];
        let rep = calibrate_binary_thresholds(&recs, 20);
        assert_eq!(rep.n, 6);
        assert!((rep.best_f1 - 1.0).abs() < 1e-6);
        assert!((0.30..=0.45).contains(&rep.best_f1_threshold));
    }

    #[test]
    fn tension_threshold_beats_confidence_when_ambiguity_is_legitimate() {
        let mut rows = Vec::new();
        for i in 0..180 {
            rows.push(TradeoffDecision {
                group: format!("ambig_{i}"),
                confidence: 0.25, // low scalar confidence, yet genuinely right!
                tension: Some(0.08),
                fast_wrong: false,
                frontier_wrong: Some(true),
                escalated: false,
            });
        }
        for i in 0..20 {
            rows.push(TradeoffDecision {
                group: format!("conflict_{i}"),
                confidence: 0.65,
                tension: Some(0.32),
                fast_wrong: true,
                frontier_wrong: Some(false),
                escalated: false,
            });
        }
        let pol = choose_escalation_policy(&rows, Some(0.05), None, None, 0.05);
        assert!(matches!(pol.rule, crate::spec::EscalationRule::Tension { threshold } if threshold <= 0.30), "{pol:?}");
        assert!(pol.automatic_share >= 0.89, "{pol:?}");

        let cost_pol = choose_escalation_policy(&rows, None, Some(0.05), None, 0.05);
        assert!(matches!(cost_pol.rule, crate::spec::EscalationRule::Tension { .. }), "{cost_pol:?}");
        assert!(cost_pol.cv_loss.is_some());
    }

    #[test]
    fn cost_ratio_picks_never_when_frontier_does_not_beat_fast() {
        let rows: Vec<TradeoffDecision> = (0..60)
            .map(|i| TradeoffDecision {
                group: format!("d{i}"),
                confidence: if i % 2 == 0 { 0.3 } else { 0.9 },
                tension: Some(0.25),
                fast_wrong: i < 6,
                frontier_wrong: Some(i < 6),
                escalated: false,
            })
            .collect();
        let pol = choose_escalation_policy(&rows, None, Some(0.05), None, 0.05);
        assert_eq!(pol.rule, crate::spec::EscalationRule::Never);
        assert_eq!(pol.escalation_rate, 0.0);
    }

    #[test]
    fn sweep_precondition_finds_best_tradeoff() {
        let rows = vec![
            ("tool_a".into(), "tool_a".into(), Some(0.92)),
            ("tool_a".into(), "tool_a".into(), Some(0.75)),
            ("NONE_RELEVANT".into(), "tool_a".into(), Some(0.35)),
            ("NONE_RELEVANT".into(), "tool_a".into(), Some(0.45)),
            ("NONE_RELEVANT".into(), "NONE_RELEVANT".into(), None),
        ];
        let (best_th, curve) = sweep_precondition_thresholds(&rows, "NONE_RELEVANT");
        assert!((0.50..=0.70).contains(&best_th), "best_th={best_th} curve={curve:?}");
        let pt = curve.iter().find(|p| p.threshold == best_th).unwrap();
        assert_eq!(pt.overall_accuracy, 1.0);
        assert_eq!(pt.valid_tool_accuracy, 1.0);
        assert_eq!(pt.abstain_accuracy, 1.0);
    }
}
