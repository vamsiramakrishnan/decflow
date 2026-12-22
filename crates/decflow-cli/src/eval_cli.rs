use crate::dataset::{load_rows, run_rows, Decision, Row};
use anyhow::{anyhow, bail, Context, Result};
use decflow_core::{
    calibrate_binary_thresholds, choose_min_confidence, confusion_summary, paired_bootstrap_macro_f1,
    parse_node_pack, NodeRef, ScoredDecision, ThresholdChoice, UNRESOLVED,
};
use decflow_providers::{MultiFrontierProvider, VcrMode, VcrProvider};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Overall chance that a chosen threshold does not meet its error target.
const ALPHA: f64 = 0.05;

pub struct EvalArgs {
    pub pack: PathBuf,
    pub dataset: PathBuf,
    pub vcr_mode: VcrMode,
    pub vcr_dir: PathBuf,
    pub resamples: usize,
    pub frontier_provider: Option<String>,
    pub frontier_url: Option<String>,
    pub frontier_auth_env: Option<String>,
    pub jobs: usize,
    pub rows_out: Option<PathBuf>,
    pub target_error: Option<f64>,
    pub pack_out: Option<PathBuf>,
    pub progress: bool,
}

pub fn load_eval_pack(path: &Path) -> Result<NodeRef> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading pack {}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("toml");
    let node = parse_node_pack(&raw, ext).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    if !matches!(node, NodeRef::Cascade(_) | NodeRef::Dag(_)) {
        bail!("{}: only cascade and dag packs can be evaluated", path.display());
    }
    Ok(node)
}

/// Run `decflow eval`. See `dataset::Row` for the dataset format.
pub fn exec_eval(args: EvalArgs) -> Result<Value> {
    let mut node = load_eval_pack(&args.pack)?;
    let rows = load_rows(&args.dataset)?;
    if let Some(t) = args.target_error {
        if !(t > 0.0 && t < 1.0) {
            bail!("--target-error must be between 0 and 1, for example 0.05");
        }
        // Old thresholds would hide the decisions the new ones are chosen from.
        match &mut node {
            NodeRef::Cascade(p) => p.config.min_confidence.clear(),
            NodeRef::Dag(p) => p.config.min_confidence.clear(),
            _ => {}
        }
    }
    if args.pack_out.is_some() && !(args.target_error.is_some() && matches!(node, NodeRef::Cascade(_))) {
        bail!("--pack-out needs --target-error and a cascade pack");
    }
    let inner = MultiFrontierProvider::from_env().with_defaults(
        args.frontier_provider,
        args.frontier_url,
        args.frontier_auth_env,
    );
    let provider = VcrProvider::new(inner, args.vcr_dir, args.vcr_mode);
    let t0 = Instant::now();
    let run = run_rows(&node, &rows, &provider, args.jobs, args.progress)?;

    if let Some(path) = &args.rows_out {
        let lines: Vec<String> = run.decisions.iter().map(serde_json::to_string).collect::<Result<_, _>>()?;
        fs::write(path, lines.join("\n") + "\n").with_context(|| format!("writing {}", path.display()))?;
    }

    let mut by_check: BTreeMap<&str, Vec<&Decision>> = BTreeMap::new();
    for d in &run.decisions {
        by_check.entry(&d.check).or_default().push(d);
    }
    let baselines = baseline_labels(&rows);
    let mut thresholds: BTreeMap<String, ThresholdChoice> = BTreeMap::new();
    let mut per_check = BTreeMap::new();
    let mut ranked: Vec<(usize, &str, usize)> = Vec::new();
    for (check, decisions) in &by_check {
        let (mut report, errors) = check_report(decisions, &baselines, args.resamples);
        if let Some(target) = args.target_error {
            let choice = choose_min_confidence(&decisions.iter().map(|d| scored(d)).collect::<Vec<_>>(), target, ALPHA);
            report["threshold"] = serde_json::to_value(&choice)?;
            thresholds.insert(check.to_string(), choice);
        }
        ranked.push((errors, check, decisions.len()));
        per_check.insert(check.to_string(), report);
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    let questions_by_errors: Vec<Value> = ranked
        .iter()
        .filter(|(errors, ..)| *errors > 0)
        .map(|(errors, check, n)| json!({"check": check, "errors": errors, "decisions": n}))
        .collect();

    if let (Some(path), NodeRef::Cascade(pack)) = (&args.pack_out, &mut node) {
        // A check whose target could not be shown is always escalated.
        pack.config.min_confidence = thresholds
            .iter()
            .filter(|(k, _)| pack.checks.iter().any(|c| c.key() == k.as_str()))
            .map(|(k, t)| (k.clone(), t.min_confidence.unwrap_or(1.1)))
            .collect();
        fs::write(path, toml::to_string_pretty(pack)?).with_context(|| format!("writing {}", path.display()))?;
    }

    let all: Vec<&Decision> = run.decisions.iter().collect();
    let escalated_rows: BTreeSet<&str> = all.iter().filter(|d| d.escalated).map(|d| d.row.as_str()).collect();
    Ok(json!({
        "pack": node.name(),
        "pack_kind": node.kind_str(),
        "rows": rows.len(),
        "escalated_rows": escalated_rows.len(),
        "elapsed_ms": t0.elapsed().as_millis(),
        "vcr_mode": args.vcr_mode,
        "telemetry": run.telemetry.rounded(),
        "totals": routes(&all),
        "questions_by_errors": questions_by_errors,
        "per_check": per_check,
    }))
}

fn scored(d: &Decision) -> ScoredDecision {
    ScoredDecision {
        group: d.group.clone(),
        confidence: d.confidence,
        wrong: d.fast != d.gold,
        escalated: d.escalated,
    }
}

/// Where decisions were made and where the errors are. `automatic_errors` are the ones no
/// uncertainty signal caught: escalation cannot fix them, but a better question may.
fn routes(decisions: &[&Decision]) -> Value {
    let count = |f: &dyn Fn(&Decision) -> bool| decisions.iter().filter(|d| f(d)).count();
    let had_fast_answer = |d: &Decision| d.fast != "bypassed";
    json!({
        "decisions": decisions.len(),
        "errors": count(&|d| d.wrong()),
        "automatic": count(&|d| !d.escalated),
        "automatic_errors": count(&|d| !d.escalated && d.wrong()),
        "escalated": count(&|d| d.escalated),
        "escalated_errors": count(&|d| d.escalated && d.wrong()),
        "escalation_fixed": count(&|d| d.escalated && had_fast_answer(d) && d.fast != d.gold && !d.wrong()),
        "escalation_broke": count(&|d| d.escalated && had_fast_answer(d) && d.fast == d.gold && d.wrong()),
        "unresolved": count(&|d| d.unresolved),
    })
}

type Baselines = BTreeMap<(String, String), String>;

/// Baseline labels by (row id, check).
fn baseline_labels(rows: &[Row]) -> Baselines {
    rows.iter()
        .enumerate()
        .flat_map(|(i, r)| r.baseline.iter().map(move |(k, v)| ((r.id_or(i), k.clone()), v.clone())))
        .collect()
}

/// Report for one check, and its number of errors.
fn check_report(decisions: &[&Decision], baselines: &Baselines, resamples: usize) -> (Value, usize) {
    let golds: Vec<String> = decisions.iter().map(|d| d.gold.clone()).collect();
    let preds: Vec<String> = decisions.iter().map(|d| d.final_value.clone()).collect();
    // An unresolved check counts as a wrong answer, but it is not a class to score.
    let labels: BTreeSet<&str> =
        golds.iter().chain(preds.iter().filter(|p| *p != UNRESOLVED)).map(String::as_str).collect();
    let labels: Vec<&str> = labels.into_iter().collect();
    let base: Vec<String> = decisions
        .iter()
        .filter_map(|d| baselines.get(&(d.row.clone(), d.check.clone())).cloned())
        .collect();
    let bootstrap = (base.len() == golds.len()).then(|| {
        let groups: Vec<String> = decisions.iter().map(|d| d.group.clone()).collect();
        paired_bootstrap_macro_f1(&golds, &preds, &base, &labels, Some(&groups), resamples, 42)
    });

    let wrong: Vec<&&Decision> = decisions.iter().filter(|d| d.wrong()).collect();
    let mut confusions: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for d in &wrong {
        *confusions.entry((&d.gold, &d.final_value)).or_default() += 1;
    }
    let common = confusions
        .iter()
        .max_by_key(|(_, n)| **n)
        .map(|((gold, said), n)| json!({"gold": gold, "answered": said, "count": n}));
    let report = json!({
        "summary": confusion_summary(&golds, &preds, &labels),
        "routes": routes(decisions),
        "most_common_error": common,
        "wrong_rows": wrong.iter().take(5).map(|d| &d.row).collect::<Vec<_>>(),
        "vs_baseline": bootstrap,
    });
    (report, wrong.len())
}

/// Run `decflow calibrate --dataset <scores.jsonl> --steps <n>`.
/// Accepts JSONL rows with `{"gold": true/false|1/0, "p": 0.0..1.0}`.
pub fn exec_calibrate(dataset_path: &Path, steps: usize) -> Result<Value> {
    let raw = fs::read_to_string(dataset_path)
        .with_context(|| format!("reading calibration dataset {}", dataset_path.display()))?;
    let mut records = Vec::new();
    for (idx, line) in raw.lines().map(str::trim).filter(|l| !l.is_empty()).enumerate() {
        let v: Value = serde_json::from_str(line)
            .with_context(|| format!("parsing calibration JSONL row {idx}"))?;
        let gold = match v.get("gold") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
            Some(Value::String(s)) => matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "entailment"),
            _ => return Err(anyhow!("row {idx} missing 'gold'")),
        };
        let p = v
            .get("p")
            .and_then(|x| x.as_f64())
            .ok_or_else(|| anyhow!("row {idx} missing numeric 'p'"))?;
        records.push((gold, p));
    }
    let report = calibrate_binary_thresholds(&records, steps);
    Ok(serde_json::to_value(report)?)
}
