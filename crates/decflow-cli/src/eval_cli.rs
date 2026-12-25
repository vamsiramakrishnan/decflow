use crate::dataset::{load_rows, run_rows, Decision, Row};
use anyhow::{anyhow, bail, Context, Result};
use decflow_core::{
    calibrate_binary_thresholds, choose_escalation_policy, choose_min_confidence,
    confusion_summary, paired_bootstrap_macro_f1, run_router_ctx,
    sweep_precondition_thresholds, CascadePack, DelegateEnvelope, EvidenceItem, HookChain,
    MemorySessionStore, NodeRef, PolicyChoice, ProvenanceLedger, ProviderError, RouterPack,
    RuntimeContext, ScoredDecision, SessionStore, Telemetry, ThresholdChoice, ToolExecutor,
    ToolOutput, ToolSpec, TradeoffDecision, UNRESOLVED,
};
use decflow_providers::{CompositeHookHandler, MultiFrontierProvider, VcrMode, VcrProvider};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Overall chance that a chosen threshold does not meet its error target.
const ALPHA: f64 = 0.05;

#[derive(clap::Args)]
pub struct EvalArgs {
    #[arg(long)]
    pub pack: PathBuf,
    #[arg(long)]
    pub dataset: PathBuf,
    #[arg(long)]
    pub frontier_provider: Option<String>,
    #[arg(long)]
    pub frontier_url: Option<String>,
    #[arg(long)]
    pub frontier_auth_env: Option<String>,
    #[arg(long, default_value = "auto", value_parser = ["off", "read", "record", "auto"])]
    pub vcr: String,
    #[arg(long)]
    pub vcr_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 1000)]
    pub resamples: usize,
    /// Rows to run at the same time.
    #[arg(long, default_value_t = 4)]
    pub jobs: usize,
    /// Write one JSON line per labelled decision, with the answer, route and scores.
    #[arg(long)]
    pub rows_out: Option<PathBuf>,
    /// Choose, for each check, the confidence below which it must be escalated so that
    /// automatic answers stay under this error rate (for example 0.05).
    #[arg(long)]
    pub target_error: Option<f64>,
    /// Relative cost of one frontier escalation divided by the cost of one error (e.g. 0.05).
    /// Enables adaptive cross-validated escalation policy selection (`never` / `confidence` /
    /// `tension` / `hybrid` / `always`).
    #[arg(long)]
    pub cost_ratio: Option<f64>,
    /// Maximum fraction of decisions allowed to escalate (0..1) when adapting escalation policy.
    #[arg(long)]
    pub max_escalation: Option<f64>,
    /// Also run a full large-model-only pass (`bypass_above_chars = 0`) so cost-ratio policy
    /// adaptation measures actual frontier accuracy rather than assuming the frontier is right.
    #[arg(long)]
    pub compare_large: bool,
    /// Write the pack with adapted thresholds or escalation policies filled in.
    #[arg(long)]
    pub pack_out: Option<PathBuf>,
    #[arg(long)]
    pub progress: bool,
}

pub fn load_eval_pack(path: &Path) -> Result<NodeRef> {
    let node = crate::load_pack(path)?;
    if !matches!(node, NodeRef::Cascade(_) | NodeRef::Dag(_) | NodeRef::Router(_)) {
        bail!("{}: only cascade, dag, and router packs can be evaluated", path.display());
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
    }
    if let Some(cr) = args.cost_ratio {
        if !(cr >= 0.0 && cr.is_finite()) {
            bail!("--cost-ratio must be non-negative and finite, for example 0.05");
        }
    }
    if let Some(me) = args.max_escalation {
        if !(0.0..=1.0).contains(&me) {
            bail!("--max-escalation must be between 0 and 1, for example 0.25");
        }
    }
    let inner = MultiFrontierProvider::from_env().with_defaults(
        args.frontier_provider.clone(),
        args.frontier_url.clone(),
        args.frontier_auth_env.clone(),
    );
    let provider = crate::open_vcr(inner, &args.vcr, &args.vcr_dir);
    let vcr_mode = VcrMode::parse(&args.vcr);
    let adapting = args.target_error.is_some() || args.cost_ratio.is_some() || args.max_escalation.is_some();
    if let NodeRef::Router(rpack) = node {
        return exec_router_eval(rpack, &rows, args, &provider);
    }
    if adapting {
        // Old thresholds/policies would hide the decisions the new ones are chosen from.
        match &mut node {
            NodeRef::Cascade(p) => {
                p.config.min_confidence.clear();
                p.config.escalation_policy.clear();
            }
            NodeRef::Dag(p) => p.config.min_confidence.clear(),
            _ => {}
        }
    }
    if args.pack_out.is_some() && !(adapting && matches!(node, NodeRef::Cascade(_))) {
        bail!("--pack-out needs --target-error, --cost-ratio, or --max-escalation (or a router pack)");
    }
    let t0 = Instant::now();
    let run = run_rows(&node, &rows, &provider, args.jobs, args.progress)?;

    let mut telemetry = run.telemetry.clone();
    let mut frontier_labels = labels_by_check(&rows, |r| &r.frontier);
    if args.compare_large {
        if let NodeRef::Cascade(ref cpack) = node {
            let mut large: CascadePack = cpack.clone();
            large.config.bypass_above_chars = Some(0);
            large.config.slice_chunks = false;
            let lrun = run_rows(&NodeRef::Cascade(large), &rows, &provider, args.jobs, args.progress)?;
            telemetry.merge(&lrun.telemetry);
            for d in lrun.decisions {
                frontier_labels.insert((d.row, d.check), d.final_value);
            }
        }
    }

    if let Some(path) = &args.rows_out {
        let lines: Vec<String> = run.decisions.iter().map(serde_json::to_string).collect::<Result<_, _>>()?;
        fs::write(path, lines.join("\n") + "\n").with_context(|| format!("writing {}", path.display()))?;
    }

    let mut by_check: BTreeMap<&str, Vec<&Decision>> = BTreeMap::new();
    for d in &run.decisions {
        by_check.entry(&d.check).or_default().push(d);
    }
    let baselines = labels_by_check(&rows, |r| &r.baseline);
    let mut thresholds: BTreeMap<String, ThresholdChoice> = BTreeMap::new();
    let mut policies: BTreeMap<String, PolicyChoice> = BTreeMap::new();
    let mut per_check = BTreeMap::new();
    let mut ranked: Vec<(usize, &str, usize)> = Vec::new();
    for (check, decisions) in &by_check {
        let (mut report, errors) = check_report(decisions, &baselines, args.resamples);
        if let Some(target) = args.target_error {
            let choice = choose_min_confidence(&decisions.iter().map(|d| scored(d)).collect::<Vec<_>>(), target, ALPHA);
            report["threshold"] = serde_json::to_value(&choice)?;
            thresholds.insert(check.to_string(), choice);
        }
        if adapting {
            let tdecs: Vec<TradeoffDecision> = decisions
                .iter()
                .map(|d| TradeoffDecision {
                    group: d.group.clone(),
                    confidence: d.confidence,
                    tension: d.scores.get("tension").copied(),
                    fast_wrong: d.fast != d.gold,
                    frontier_wrong: frontier_labels
                        .get(&(d.row.clone(), d.check.clone()))
                        .map(|fl| fl != &d.gold)
                        .or_else(|| (d.escalated && d.fast != "bypassed").then(|| d.final_value != d.gold)),
                    escalated: d.escalated,
                })
                .collect();
            let pol = choose_escalation_policy(&tdecs, args.target_error, args.cost_ratio, args.max_escalation, ALPHA);
            report["policy"] = serde_json::to_value(&pol)?;
            policies.insert(check.to_string(), pol);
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
        if args.cost_ratio.is_some() || args.max_escalation.is_some() {
            pack.config.min_confidence.clear();
            pack.config.escalation_policy = policies
                .iter()
                .filter(|(k, _)| pack.checks.iter().any(|c| c.key() == k.as_str()))
                .map(|(k, p)| (k.clone(), p.rule.clone()))
                .collect();
        } else if args.target_error.is_some() {
            // Preserve backward-compatible min_confidence while also emitting adaptive policy if tension wins.
            pack.config.min_confidence = thresholds
                .iter()
                .filter(|(k, _)| pack.checks.iter().any(|c| c.key() == k.as_str()))
                .map(|(k, t)| (k.clone(), t.min_confidence.unwrap_or(1.1)))
                .collect();
            pack.config.escalation_policy = policies
                .iter()
                .filter(|(k, p)| {
                    pack.checks.iter().any(|c| c.key() == k.as_str())
                        && matches!(p.rule, decflow_core::EscalationRule::Tension { .. })
                })
                .map(|(k, p)| (k.clone(), p.rule.clone()))
                .collect();
        }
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
        "vcr_mode": vcr_mode,
        "telemetry": telemetry.rounded(),
        "totals": routes(&all),
        "questions_by_errors": questions_by_errors,
        "per_check": per_check,
    }))
}

struct DryRunEvalExecutor {
    mock_outputs: BTreeMap<String, String>,
    called: Mutex<Vec<String>>,
}

impl ToolExecutor for DryRunEvalExecutor {
    fn execute(&self, tool: &ToolSpec, _env: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
        if let Ok(mut c) = self.called.lock() {
            c.push(tool.id.clone());
        }
        let ev = self
            .mock_outputs
            .get(&tool.id)
            .cloned()
            .unwrap_or_else(|| format!("(dry-run) executed {}", tool.id));
        Ok(ToolOutput {
            evidence: Some(ev),
            images: Vec::new(),
            resolved: BTreeMap::from([(format!("ran_{}", tool.id), json!(true))]),
        })
    }
}

struct DryRunNodeLoader;

impl decflow_core::NodeLoader for DryRunNodeLoader {
    fn load_node(&self, path: &str) -> Result<NodeRef, ProviderError> {
        Err(ProviderError::Protocol(format!("nested node '{path}' is not loaded in dry-run router eval")))
    }
}

fn exec_router_eval(
    mut pack: RouterPack,
    rows: &[Row],
    args: EvalArgs,
    provider: &VcrProvider<MultiFrontierProvider>,
) -> Result<Value> {
    let hook_base = args.pack.parent().unwrap_or_else(|| Path::new("."));
    let hook_handler = CompositeHookHandler::new()
        .with_base_dir(hook_base)
        .with_multi_provider(Arc::new(MultiFrontierProvider::from_env()));
    let hooks = HookChain::new(pack.hooks.clone());
    let loader = DryRunNodeLoader;
    let abstain_label = "NONE_RELEVANT";

    let t0 = Instant::now();
    let mut telemetry = Telemetry::default();
    let mut out_rows = Vec::with_capacity(rows.len());
    let mut sweep_rows = Vec::with_capacity(rows.len());
    let mut ok = 0usize;
    let mut v_ok = 0usize;
    let mut v_n = 0usize;
    let mut a_ok = 0usize;
    let mut a_n = 0usize;

    for (i, row) in rows.iter().enumerate() {
        let id = row.id_or(i);
        let gold = row
            .gold
            .get("tool")
            .cloned()
            .or_else(|| row.gold.values().next().cloned())
            .unwrap_or_else(|| abstain_label.to_string());
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("dataset", row.input.as_str()));
        let exec = DryRunEvalExecutor {
            mock_outputs: row.tool_outputs.clone(),
            called: Mutex::new(Vec::new()),
        };
        let mut store = MemorySessionStore::default();
        let mut rec = decflow_core::SessionRecorder::new(format!("eval_{id}"), &mut store)
            .map_err(|e| anyhow!(e))?;
        let res = {
            let mut ctx = RuntimeContext {
                decision: provider,
                frontier: provider,
                executor: &exec,
                hooks: &hooks,
                hook_handler: &hook_handler,
                node_loader: &loader,
                recorder: Some(&mut rec),
                session_id: format!("eval_{id}"),
                depth: 0,
                active_packs: BTreeSet::new(),
            };
            run_router_ctx(&pack, &id, &mut ledger, &[], &mut ctx)?
        };
        telemetry.merge(&res.telemetry);
        let executed = exec.called.lock().map(|v| v.clone()).unwrap_or_default();
        let pred = executed.first().cloned().unwrap_or_else(|| abstain_label.to_string());
        let mut min_precond: Option<f64> = None;
        let mut stage1_tool = pred.clone();
        for ev in store.load_all().unwrap_or_default() {
            if ev.kind == "precondition_checked" {
                if let Some(t) = ev.payload.get("tool").and_then(|v| v.as_str()) {
                    stage1_tool = t.to_string();
                }
                if let Some(ms) = ev.payload.get("min_score").and_then(|v| v.as_f64()) {
                    min_precond = Some(min_precond.map_or(ms, |m| m.min(ms)));
                }
            }
        }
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
        sweep_rows.push((gold.clone(), stage1_tool.clone(), min_precond));
        out_rows.push(json!({
            "row": id,
            "group": row.group(),
            "gold": gold,
            "pred": pred,
            "stage1_tool": stage1_tool,
            "min_precondition_score": min_precond,
            "executed": executed,
            "escalated": res.escalated,
        }));
    }

    if let Some(path) = &args.rows_out {
        let lines: Vec<String> = out_rows.iter().map(serde_json::to_string).collect::<Result<_, _>>()?;
        fs::write(path, lines.join("\n") + "\n").with_context(|| format!("writing {}", path.display()))?;
    }

    let (best_th, curve) = sweep_precondition_thresholds(&sweep_rows, abstain_label);
    if let Some(path) = &args.pack_out {
        pack.precondition_threshold = best_th;
        fs::write(path, toml::to_string_pretty(&pack)?).with_context(|| format!("writing {}", path.display()))?;
    }
    let n = rows.len().max(1) as f64;
    Ok(json!({
        "pack": pack.name,
        "pack_kind": "router",
        "rows": rows.len(),
        "elapsed_ms": t0.elapsed().as_millis(),
        "vcr_mode": VcrMode::parse(&args.vcr),
        "telemetry": telemetry.rounded(),
        "overall_accuracy": (ok as f64 / n * 10000.0).round() / 10000.0,
        "valid_tool_accuracy": if v_n > 0 { (v_ok as f64 / v_n as f64 * 10000.0).round() / 10000.0 } else { 0.0 },
        "abstain_accuracy": if a_n > 0 { (a_ok as f64 / a_n as f64 * 10000.0).round() / 10000.0 } else { 0.0 },
        "recommended_precondition_threshold": best_th,
        "precondition_curve": curve,
    }))
}

type Labels = BTreeMap<(String, String), String>;

/// One of a dataset's extra label sets, by (row id, check).
fn labels_by_check(rows: &[Row], of: fn(&Row) -> &BTreeMap<String, String>) -> Labels {
    rows.iter()
        .enumerate()
        .flat_map(|(i, r)| of(r).iter().map(move |(k, v)| ((r.id_or(i), k.clone()), v.clone())))
        .collect()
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

/// Report for one check, and its number of errors.
fn check_report(decisions: &[&Decision], baselines: &Labels, resamples: usize) -> (Value, usize) {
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
