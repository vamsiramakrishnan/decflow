use crate::cascade::{run_cascade, CheckOutcome};
use crate::ledger::ProvenanceLedger;
use crate::provider::{DecisionProvider, FrontierProvider, ProviderError};
use crate::spec::{CascadeConfig, CascadePack, CheckSpec};
use crate::telemetry::Telemetry;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One node inside a static compiled DAG workflow.
/// Unlike `ToolRouter`, DAGs incur zero routing-call overhead and execute each
/// topological wave in a single batched `gemini-decision-2` prefill call!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagNode {
    pub id: String,
    pub check: CheckSpec,
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Optional conditional branch guard: node runs only if every `dep_id -> value` matches.
    #[serde(default)]
    pub when: BTreeMap<String, String>,
}

/// Declarative static compiled DAG pack (TOML/JSON).
/// Ideal for high-volume, well-understood classification/intake/compliance pipelines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagPack {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub config: CascadeConfig,
    pub nodes: Vec<DagNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagResult {
    pub pack: String,
    pub waves: Vec<Vec<String>>,
    /// Nodes whose `when` guard did not match.
    pub skipped: Vec<String>,
    /// Nodes that ran and have no valid answer (see `CheckOutcome::is_unresolved`).
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Nodes that did not run because a `when` guard depends on an unresolved or blocked node.
    #[serde(default)]
    pub blocked: Vec<String>,
    pub outcomes: BTreeMap<String, CheckOutcome>,
    pub telemetry: Telemetry,
}

/// Validate acyclicity and dependency existence, returning deterministic topological waves.
pub fn compile_dag(pack: &DagPack) -> Result<Vec<Vec<String>>, ProviderError> {
    let ids: BTreeSet<&str> = pack.nodes.iter().map(|n| n.id.as_str()).collect();
    if ids.len() != pack.nodes.len() {
        return Err(ProviderError::Protocol(format!(
            "DAG '{}' contains duplicate node ids",
            pack.name
        )));
    }
    for n in &pack.nodes {
        for dep in &n.depends_on {
            if !ids.contains(dep.as_str()) {
                return Err(ProviderError::Protocol(format!(
                    "DAG '{}' node '{}' depends on unknown node '{dep}'",
                    pack.name, n.id
                )));
            }
        }
        for dep in n.when.keys() {
            if !ids.contains(dep.as_str()) {
                return Err(ProviderError::Protocol(format!(
                    "DAG '{}' node '{}' guard references unknown node '{dep}'",
                    pack.name, n.id
                )));
            }
        }
    }

    let mut remaining: BTreeSet<String> = pack.nodes.iter().map(|n| n.id.clone()).collect();
    let mut done: BTreeSet<String> = BTreeSet::new();
    let mut waves: Vec<Vec<String>> = Vec::new();

    while !remaining.is_empty() {
        let mut wave: Vec<String> = pack
            .nodes
            .iter()
            .filter(|n| remaining.contains(&n.id))
            .filter(|n| {
                n.depends_on.iter().all(|d| done.contains(d))
                    && n.when.keys().all(|d| done.contains(d))
            })
            .map(|n| n.id.clone())
            .collect();
        if wave.is_empty() {
            return Err(ProviderError::Protocol(format!(
                "DAG '{}' contains a dependency cycle involving {:?}",
                pack.name, remaining
            )));
        }
        wave.sort();
        for id in &wave {
            remaining.remove(id);
            done.insert(id.clone());
        }
        waves.push(wave);
    }
    Ok(waves)
}

/// Execute a validated `DagPack`: each wave runs in 1 batched `SharedContextCascade` call
/// with optional `when` branching and validated defaults (`>16k`, `window=±1`, `thinking=low`).
pub fn run_dag(
    pack: &DagPack,
    ledger: &mut ProvenanceLedger,
    decision_provider: &dyn DecisionProvider,
    frontier_provider: &dyn FrontierProvider,
) -> Result<DagResult, ProviderError> {
    let plan = compile_dag(pack)?;
    let has_check = |k: &str| pack.nodes.iter().any(|n| n.check.key() == k);
    if let Some(k) = pack.config.min_confidence.keys().find(|k| !has_check(k)) {
        return Err(ProviderError::Protocol(format!("min_confidence names '{k}', which is not a check in '{}'", pack.name)));
    }
    let by_id: BTreeMap<&str, &DagNode> = pack.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut outcomes: BTreeMap<String, CheckOutcome> = BTreeMap::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut unresolved: Vec<String> = Vec::new();
    let mut blocked: Vec<String> = Vec::new();
    let mut executed_waves: Vec<Vec<String>> = Vec::new();
    let mut telemetry = Telemetry::default();

    for wave in plan {
        let mut checks: Vec<CheckSpec> = Vec::new();
        let mut run_ids: Vec<String> = Vec::new();
        let mut id_to_check_key: Vec<(String, String)> = Vec::new();

        for nid in wave {
            let node = by_id[nid.as_str()];
            // A guard on a node without an answer is neither true nor false.
            let mut unknown = false;
            let mut mismatch = false;
            for (dep, val) in &node.when {
                match outcomes.get(dep) {
                    Some(o) => match o.answer() {
                        Some(answer) => mismatch |= !answer.eq_ignore_ascii_case(val),
                        None => unknown = true,
                    },
                    None if blocked.contains(dep) => unknown = true,
                    None => mismatch = true,
                }
            }
            if mismatch {
                skipped.push(nid);
                continue;
            }
            if unknown {
                blocked.push(nid);
                continue;
            }
            id_to_check_key.push((nid.clone(), node.check.key().to_string()));
            checks.push(node.check.clone());
            run_ids.push(nid);
        }

        if checks.is_empty() {
            continue;
        }
        let mut config = pack.config.clone();
        config.min_confidence.retain(|k, _| checks.iter().any(|c| c.key() == k));
        let sub_pack = CascadePack {
            name: format!("{}::wave_{}", pack.name, executed_waves.len()),
            description: pack.description.clone(),
            config,
            checks,
        };
        let res = run_cascade(&sub_pack, ledger, decision_provider, frontier_provider)?;
        telemetry.merge(&res.telemetry);
        for (nid, ckey) in id_to_check_key {
            if let Some(out) = res.outcomes.get(&ckey) {
                if out.is_unresolved() {
                    unresolved.push(nid.clone());
                }
                outcomes.insert(nid, out.clone());
            }
        }
        executed_waves.push(run_ids);
    }

    Ok(DagResult {
        pack: pack.name.clone(),
        waves: executed_waves,
        skipped,
        unresolved,
        blocked,
        outcomes,
        telemetry: telemetry.rounded(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::EvidenceItem;
    use crate::provider::{
        DecisionAnswer, DecisionQuestion, DecisionRequest, DecisionResponse, FrontierRequest,
        FrontierResponse,
    };
    use crate::telemetry::ApiUsage;
    use std::cell::RefCell;

    struct MockDec {
        calls: RefCell<usize>,
    }
    impl DecisionProvider for MockDec {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            *self.calls.borrow_mut() += 1;
            let mut answers = BTreeMap::new();
            for (k, q) in &req.questions {
                if matches!(q, DecisionQuestion::Noul { .. }) {
                    let p = if k.starts_with("has_nda") { 0.92 } else { 0.12 };
                    answers.insert(k.clone(), DecisionAnswer::Noul { noul: p, confidence: 0.95 });
                }
            }
            Ok(DecisionResponse { answers, usage: ApiUsage::default() })
        }
    }
    struct UnusedFront;
    impl FrontierProvider for UnusedFront {
        fn generate(&self, _req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
            unreachable!("not escalated")
        }
    }

    #[test]
    fn dag_compiles_detects_cycles_and_branches_conditionally() {
        let pack = DagPack {
            name: "intake_dag".into(),
            description: "".into(),
            config: CascadeConfig::default(),
            nodes: vec![
                DagNode {
                    id: "has_nda".into(),
                    check: CheckSpec::Noul { key: "has_nda".into(), instructions: "NDA?".into(), threshold: 0.5 },
                    depends_on: vec![],
                    when: BTreeMap::new(),
                },
                DagNode {
                    id: "nda_term".into(),
                    check: CheckSpec::Noul { key: "nda_term".into(), instructions: "Term > 3y?".into(), threshold: 0.5 },
                    depends_on: vec!["has_nda".into()],
                    when: BTreeMap::from([("has_nda".into(), "yes".into())]),
                },
                DagNode {
                    id: "skip_me".into(),
                    check: CheckSpec::Noul { key: "skip_me".into(), instructions: "Unused".into(), threshold: 0.5 },
                    depends_on: vec!["has_nda".into()],
                    when: BTreeMap::from([("has_nda".into(), "no".into())]),
                },
            ],
        };
        let dec = MockDec { calls: RefCell::new(0) };
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(EvidenceItem::new("doc", "Mutual NDA."));
        let res = run_dag(&pack, &mut ledger, &dec, &UnusedFront).unwrap();
        assert_eq!(res.waves.len(), 2);
        assert_eq!(res.skipped, vec!["skip_me".to_string()]);
        assert_eq!(res.outcomes["has_nda"].final_value, "yes");
        assert!(res.outcomes.contains_key("nda_term"));
        assert_eq!(*dec.calls.borrow(), 2);

        // Cycle check
        let cyc = DagPack {
            name: "bad".into(),
            description: "".into(),
            config: CascadeConfig::default(),
            nodes: vec![
                DagNode {
                    id: "a".into(),
                    check: CheckSpec::Noul { key: "a".into(), instructions: "".into(), threshold: 0.5 },
                    depends_on: vec!["b".into()],
                    when: BTreeMap::new(),
                },
                DagNode {
                    id: "b".into(),
                    check: CheckSpec::Noul { key: "b".into(), instructions: "".into(), threshold: 0.5 },
                    depends_on: vec!["a".into()],
                    when: BTreeMap::new(),
                },
            ],
        };
        assert!(compile_dag(&cyc).is_err());
    }
}
