use anyhow::{anyhow, Context, Result};
use decflow_core::{
    calibrate_binary_thresholds, confusion_summary, paired_bootstrap_macro_f1, parse_node_pack,
    run_cascade, run_dag, EvidenceItem, NodeRef, ProvenanceLedger, Telemetry,
    UNRESOLVED,
};
use decflow_providers::{MultiFrontierProvider, VcrMode, VcrProvider};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Run `decflow eval --pack <cascade_or_dag.toml> --dataset <file.jsonl>`.
/// JSONL schema per row:
///   `{"id": "row-1", "input": "text...", "group": "doc-1", "gold": {"check_k": "label"}, "baseline": {"check_k": "label"}}`
#[allow(clippy::too_many_arguments)]
pub fn exec_eval(
    pack_path: &Path,
    dataset_path: &Path,
    vcr_mode: VcrMode,
    vcr_dir: PathBuf,
    n_resamples: usize,
    frontier_provider: Option<String>,
    frontier_url: Option<String>,
    frontier_auth_env: Option<String>,
    progress: bool,
) -> Result<Value> {
    let raw_pack = fs::read_to_string(pack_path)
        .with_context(|| format!("reading pack {}", pack_path.display()))?;
    let ext = pack_path.extension().and_then(|e| e.to_str()).unwrap_or("toml");
    let node = parse_node_pack(&raw_pack, ext).map_err(|e| anyhow!("{}: {e}", pack_path.display()))?;
    if !matches!(node, NodeRef::Cascade(_) | NodeRef::Dag(_)) {
        return Err(anyhow!("`decflow eval` currently supports CascadePack and DagPack"));
    }

    let ds_raw = fs::read_to_string(dataset_path)
        .with_context(|| format!("reading dataset {}", dataset_path.display()))?;
    let rows: Vec<Value> = ds_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).context("parsing dataset JSONL line"))
        .collect::<Result<_>>()?;

    let inner = MultiFrontierProvider::from_env().with_defaults(
        frontier_provider,
        frontier_url,
        frontier_auth_env,
    );
    let provider = VcrProvider::new(inner, vcr_dir, vcr_mode);

    let mut golds_by_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut preds_by_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut base_by_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut groups_by_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut telemetry = Telemetry::default();
    let mut escalated_rows = 0usize;
    let t0 = Instant::now();

    for (idx, row) in rows.iter().enumerate() {
        let text = row
            .get("input")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("dataset row {idx} missing string 'input'"))?;
        let group = row
            .get("group")
            .or_else(|| row.get("id"))
            .and_then(|v| v.as_str())
            .unwrap_or("doc")
            .to_string();
        if progress {
            eprint!("\reval {}/{}...", idx + 1, rows.len());
        }

        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("dataset", text));

        let outcomes: BTreeMap<String, String> = match &node {
            NodeRef::Cascade(p) => {
                let res = run_cascade(p, &mut ledger, &provider, &provider).map_err(|e| anyhow!(e))?;
                telemetry.merge(&res.telemetry);
                if !res.flagged_checks.is_empty() {
                    escalated_rows += 1;
                }
                res.outcomes
                    .into_iter()
                    .map(|(k, v)| (k, v.final_value))
                    .collect()
            }
            NodeRef::Dag(p) => {
                let res = run_dag(p, &mut ledger, &provider, &provider).map_err(|e| anyhow!(e))?;
                telemetry.merge(&res.telemetry);
                if res.outcomes.values().any(|v| v.escalated) {
                    escalated_rows += 1;
                }
                res.outcomes
                    .into_iter()
                    .map(|(k, v)| (k, v.final_value))
                    .collect()
            }
            _ => unreachable!(),
        };

        if let Some(Value::Object(gold_map)) = row.get("gold") {
            let base_map = row.get("baseline").and_then(|v| v.as_object());
            for (k, gv) in gold_map {
                let Some(gs) = gv.as_str() else { continue };
                let ps = outcomes.get(k).map(|s| s.as_str()).unwrap_or("");
                golds_by_key.entry(k.clone()).or_default().push(gs.to_string());
                preds_by_key.entry(k.clone()).or_default().push(ps.to_string());
                groups_by_key.entry(k.clone()).or_default().push(group.clone());
                if let Some(bm) = base_map {
                    if let Some(bs) = bm.get(k).and_then(|v| v.as_str()) {
                        base_by_key.entry(k.clone()).or_default().push(bs.to_string());
                    }
                }
            }
        }
    }
    if progress {
        eprintln!();
    }

    let mut per_check = BTreeMap::new();
    for (k, gs) in &golds_by_key {
        let ps = preds_by_key.get(k).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut label_set: BTreeSet<&str> = BTreeSet::new();
        // An unresolved check counts as a wrong answer, but it is not a class to score.
        for s in gs.iter().chain(ps.iter().filter(|p| *p != UNRESOLVED)) {
            label_set.insert(s.as_str());
        }
        let labels: Vec<&str> = label_set.into_iter().collect();
        let summary = confusion_summary(gs, ps, &labels);
        let bootstrap = base_by_key.get(k).filter(|b| b.len() == gs.len()).map(|bs| {
            let grps = groups_by_key.get(k).map(|v| v.as_slice());
            paired_bootstrap_macro_f1(gs, ps, bs, &labels, grps, n_resamples, 42)
        });
        per_check.insert(
            k.clone(),
            json!({
                "summary": summary,
                "unresolved": ps.iter().filter(|p| *p == UNRESOLVED).count(),
                "vs_baseline": bootstrap,
            }),
        );
    }

    Ok(json!({
        "pack": node.name(),
        "pack_kind": node.kind_str(),
        "rows": rows.len(),
        "escalated_rows": escalated_rows,
        "elapsed_ms": t0.elapsed().as_millis(),
        "vcr_mode": vcr_mode,
        "telemetry": telemetry.rounded(),
        "per_check": per_check,
    }))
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
