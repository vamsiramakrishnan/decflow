//! Labelled JSONL datasets, and running a pack over them. Shared by `eval` and `refine`.
use anyhow::{anyhow, bail, Context, Result};
use decflow_core::{
    run_cascade, run_dag, CheckOutcome, DecisionProvider, EvidenceItem, FrontierProvider, NodeRef,
    ProvenanceLedger, Telemetry,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

/// One dataset line:
/// `{"id": "r1", "group": "doc-1", "input": "...", "gold": {"check": "label"}}`.
#[derive(Debug, Clone, Deserialize)]
pub struct Row {
    #[serde(default)]
    pub id: Option<String>,
    /// Document the row came from. Rows of one group are not independent.
    #[serde(default)]
    pub group: Option<String>,
    pub input: String,
    #[serde(default)]
    pub gold: BTreeMap<String, String>,
    /// Another system's labels, to compare against.
    #[serde(default)]
    pub baseline: BTreeMap<String, String>,
    /// Optional frontier/large-model labels per check (for cost-aware policy adaptation).
    #[serde(default)]
    pub frontier: BTreeMap<String, String>,
    /// Optional mock tool outputs for dry-run `RouterPack` evaluation (`tool_id -> evidence text`).
    #[serde(default)]
    pub tool_outputs: BTreeMap<String, String>,
    /// Checks to run on this row. All of them if absent.
    #[serde(default)]
    pub checks: Option<Vec<String>>,
}

impl Row {
    /// The row's id, or its position in the file.
    pub fn id_or(&self, index: usize) -> String {
        self.id.clone().unwrap_or_else(|| index.to_string())
    }

    pub fn group(&self) -> &str {
        self.group.as_deref().or(self.id.as_deref()).unwrap_or("doc")
    }
}

/// What the pack decided for one labelled check on one row.
#[derive(Debug, Clone, Serialize)]
pub struct Decision {
    pub row: String,
    pub group: String,
    pub check: String,
    pub gold: String,
    pub fast: String,
    /// Empty if the pack gave no outcome, for example on a DAG branch not taken.
    #[serde(rename = "final")]
    pub final_value: String,
    pub escalated: bool,
    pub unresolved: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub confidence: f64,
    pub scores: BTreeMap<String, f64>,
}

impl Decision {
    pub fn wrong(&self) -> bool {
        self.final_value != self.gold
    }

    fn new(row: &Row, id: &str, check: &str, gold: &str, outcome: Option<&CheckOutcome>) -> Self {
        Self {
            row: id.to_string(),
            group: row.group().to_string(),
            check: check.to_string(),
            gold: gold.to_string(),
            fast: outcome.map(|o| o.fast_value.clone()).unwrap_or_default(),
            final_value: outcome.map(|o| o.final_value.clone()).unwrap_or_default(),
            escalated: outcome.is_some_and(|o| o.escalated),
            unresolved: outcome.is_some_and(CheckOutcome::is_unresolved),
            reason: outcome.and_then(|o| o.escalation_reason.clone()),
            confidence: outcome.and_then(|o| o.scores.get("confidence").copied()).unwrap_or(0.0),
            scores: outcome.map(|o| o.scores.clone()).unwrap_or_default(),
        }
    }
}

pub fn load_rows(path: &Path) -> Result<Vec<Row>> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading dataset {}", path.display()))?;
    let mut rows = Vec::new();
    for (n, line) in raw.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let row = serde_json::from_str(line).with_context(|| format!("{} line {}", path.display(), n + 1))?;
        rows.push(row);
    }
    if rows.is_empty() {
        bail!("{} has no rows", path.display());
    }
    Ok(rows)
}

pub struct RunResult {
    /// Decisions on labelled checks, in dataset order.
    pub decisions: Vec<Decision>,
    pub telemetry: Telemetry,
}

type RowResult = (Vec<Decision>, Telemetry);

/// Failed rows after which a run gives up, so a missing key does not fail every row in turn.
const MAX_FAILURES: usize = 5;

/// Run the pack over every row, `jobs` rows at a time. The result does not depend on `jobs`.
pub fn run_rows<P>(node: &NodeRef, rows: &[Row], provider: &P, jobs: usize, progress: bool) -> Result<RunResult>
where
    P: DecisionProvider + FrontierProvider + Sync,
{
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<RowResult>>> = Mutex::new(rows.iter().map(|_| None).collect());
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    thread::scope(|s| {
        for _ in 0..jobs.clamp(1, rows.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let give_up = failures.lock().map_or(true, |f| f.len() >= MAX_FAILURES);
                if i >= rows.len() || give_up {
                    return;
                }
                match run_row(node, &rows[i], i, provider) {
                    Ok(r) => {
                        if let Ok(mut all) = results.lock() {
                            all[i] = Some(r);
                        }
                    }
                    Err(e) => {
                        if let Ok(mut f) = failures.lock() {
                            f.push(format!("row {}: {e:#}", rows[i].id_or(i)));
                        }
                    }
                }
                if progress {
                    eprint!("\r{}/{} rows", done.fetch_add(1, Ordering::Relaxed) + 1, rows.len());
                }
            });
        }
    });
    if progress {
        eprintln!();
    }
    let failures = failures.into_inner().map_err(|_| anyhow!("an eval worker panicked"))?;
    if let Some(first) = failures.first() {
        bail!(
            "{} of {} rows failed, first {first}\nFinished model calls are kept with --vcr auto, so running again continues from here.",
            failures.len(),
            rows.len()
        );
    }
    let results = results.into_inner().map_err(|_| anyhow!("an eval worker panicked"))?;
    let mut out = RunResult { decisions: Vec::new(), telemetry: Telemetry::default() };
    for (decisions, telemetry) in results.into_iter().flatten() {
        out.decisions.extend(decisions);
        out.telemetry.merge(&telemetry);
    }
    Ok(out)
}

/// Ask a cascade or dag pack about the ledger.
pub fn run_node<P>(node: &NodeRef, ledger: &mut ProvenanceLedger, provider: &P) -> Result<(BTreeMap<String, CheckOutcome>, Telemetry)>
where
    P: DecisionProvider + FrontierProvider,
{
    Ok(match node {
        NodeRef::Cascade(p) => run_cascade(p, ledger, provider, provider).map(|r| (r.outcomes, r.telemetry))?,
        NodeRef::Dag(p) => run_dag(p, ledger, provider, provider).map(|r| (r.outcomes, r.telemetry))?,
        _ => bail!("only cascade and dag packs give labels"),
    })
}

fn run_row<P>(node: &NodeRef, row: &Row, index: usize, provider: &P) -> Result<RowResult>
where
    P: DecisionProvider + FrontierProvider,
{
    let mut ledger = ProvenanceLedger::new();
    ledger.add_evidence(EvidenceItem::new("dataset", row.input.as_str()));
    let (outcomes, telemetry) = match (node, &row.checks) {
        (_, None) => run_node(node, &mut ledger, provider)?,
        (NodeRef::Cascade(p), Some(keys)) => {
            run_node(&NodeRef::Cascade(p.only(keys).map_err(|e| anyhow!(e))?), &mut ledger, provider)?
        }
        _ => bail!("`checks` on a row works with cascade packs only"),
    };
    let id = row.id_or(index);
    let decisions = row
        .gold
        .iter()
        .map(|(check, gold)| Decision::new(row, &id, check, gold, outcomes.get(check)))
        .collect();
    Ok((decisions, telemetry))
}
