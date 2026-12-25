//! `decflow refine`: use labelled data to repair the questions a pack gets wrong.
use crate::dataset::{load_rows, run_rows, Decision, Row};
use crate::eval_cli::load_eval_pack;
use anyhow::{anyhow, bail, Context, Result};
use decflow_core::{
    judge, parse_proposals, refine_prompt, sha256_hex, CascadePack, CheckSpec, DecisionProvider, Example,
    FrontierProvider, FrontierRequest, NodeRef, Telemetry, Verdict,
};
use decflow_providers::MultiFrontierProvider;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

/// Chance of accepting a check that is no better.
const ALPHA: f64 = 0.05;
/// Fewer mistakes than this show no pattern to learn from.
const MIN_ERRORS: usize = 3;
const MAX_WRONG_SHOWN: usize = 8;
const MAX_RIGHT_SHOWN: usize = 6;
const MAX_PROMPT_CHARS: usize = 80_000;

#[derive(clap::Args)]
pub struct RefineArgs {
    #[arg(long)]
    pub pack: PathBuf,
    /// Labelled JSONL, as for `eval`. Keep your final test data out of it.
    #[arg(long)]
    pub dataset: PathBuf,
    /// Where to write the new pack.
    #[arg(long)]
    pub out: PathBuf,
    /// Check to work on. Repeat for several. Default: the ones with the most errors.
    #[arg(long = "check")]
    pub checks: Vec<String>,
    #[arg(long, default_value_t = 3)]
    pub max_checks: usize,
    /// Proposals to ask for, for each check.
    #[arg(long, default_value_t = 3)]
    pub candidates: usize,
    /// Model that writes the proposals. Default: the pack's frontier model.
    #[arg(long)]
    pub model: Option<String>,
    /// Thinking level for writing proposals. The pack's own level is not changed.
    #[arg(long, default_value = "high")]
    pub thinking: String,
    #[arg(long, default_value = "auto", value_parser = ["off", "read", "record", "auto"])]
    pub vcr: String,
    #[arg(long)]
    pub vcr_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 4)]
    pub jobs: usize,
    #[arg(long)]
    pub progress: bool,
}

/// Half of the documents labelled for `check`. Proposals are written from the other half and
/// judged on this one. Documents are paired up by expert label first, so a rare label is
/// present in both halves. The split never looks at the pack's answers.
fn kept_back(rows: &[Row], check: &str) -> BTreeSet<String> {
    let mut labels: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for r in rows {
        if let Some(gold) = r.gold.get(check) {
            labels.entry(r.group()).or_default().insert(gold);
        }
    }
    let mut order: Vec<_> = labels.into_iter().map(|(g, l)| (l, sha256_hex(g.as_bytes()), g)).collect();
    order.sort();
    order.into_iter().skip(1).step_by(2).map(|(_, _, g)| g.to_string()).collect()
}

/// The rows labelled for one check, asking only that check.
fn rows_for(rows: &[Row], check: &str) -> Vec<Row> {
    rows.iter()
        .enumerate()
        .filter_map(|(i, r)| {
            let gold = r.gold.get(check)?.clone();
            Some(Row {
                id: Some(r.id_or(i)),
                group: Some(r.group().to_string()),
                input: r.input.clone(),
                gold: BTreeMap::from([(check.to_string(), gold)]),
                baseline: BTreeMap::new(),
                frontier: BTreeMap::new(),
                tool_outputs: BTreeMap::new(),
                checks: None,
            })
        })
        .collect()
}

fn with_check(pack: &CascadePack, check: &CheckSpec) -> Result<CascadePack> {
    let mut only = pack.only(&[check.key().to_string()]).map_err(|e| anyhow!(e))?;
    only.checks = vec![check.clone()];
    only.config.wordings.clear();
    // Chosen for the old question.
    only.config.min_confidence.clear();
    only.config.escalation_policy.clear();
    Ok(only)
}

/// Mistakes first by kind of confusion, so one common mistake does not crowd out the others.
fn pick_examples(decisions: &[Decision], texts: &BTreeMap<String, &str>, wrong: bool, limit: usize, room: &mut usize) -> Vec<Example> {
    let mut kinds: BTreeMap<(&str, &str), Vec<&Decision>> = BTreeMap::new();
    for d in decisions.iter().filter(|d| d.wrong() == wrong) {
        kinds.entry((&d.gold, &d.final_value)).or_default().push(d);
    }
    let mut out = Vec::new();
    let most = kinds.values().map(Vec::len).max().unwrap_or(0);
    for i in 0..most {
        for d in kinds.values().filter_map(|v| v.get(i)) {
            let Some(text) = texts.get(&d.row) else { continue };
            let size = text.chars().count();
            if out.len() < limit && size <= *room {
                *room -= size;
                out.push(Example { text: text.to_string(), gold: d.gold.clone(), answered: d.final_value.clone() });
            }
        }
    }
    out
}

pub fn exec_refine(args: RefineArgs) -> Result<Value> {
    let NodeRef::Cascade(mut pack) = load_eval_pack(&args.pack)? else {
        bail!("refine works with cascade packs");
    };
    let rows = load_rows(&args.dataset)?;
    let documents = rows.iter().map(Row::group).collect::<BTreeSet<_>>().len();
    if documents < 10 {
        bail!("refine needs at least 10 documents (`group` values), and {} has {documents}", args.dataset.display());
    }
    let kept: BTreeMap<String, BTreeSet<String>> =
        pack.checks.iter().map(|c| (c.key().to_string(), kept_back(&rows, c.key()))).collect();
    let provider = crate::open_vcr(MultiFrontierProvider::from_env(), &args.vcr, &args.vcr_dir);

    if args.progress {
        eprintln!("running {} as it is", pack.name);
    }
    let first = run_rows(&NodeRef::Cascade(pack.clone()), &rows, &provider, args.jobs, args.progress)?;
    let mut telemetry = first.telemetry.clone();
    let mut errors: BTreeMap<&str, usize> = BTreeMap::new();
    // Rank by the shown half only. Using the judging half too would favour checks that were
    // unlucky there, and make any replacement look better than it is.
    for d in first.decisions.iter().filter(|d| d.wrong()) {
        if kept.get(&d.check).is_some_and(|k| !k.contains(&d.group)) {
            *errors.entry(&d.check).or_default() += 1;
        }
    }
    let targets: Vec<String> = if args.checks.is_empty() {
        let mut ranked: Vec<(&str, usize)> = errors.into_iter().filter(|(_, n)| *n >= MIN_ERRORS).collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        ranked.into_iter().take(args.max_checks).map(|(k, _)| k.to_string()).collect()
    } else {
        args.checks.clone()
    };

    let mut reports = Vec::new();
    for key in &targets {
        if args.progress {
            eprintln!("working on {key}");
        }
        let check = pack
            .checks
            .iter()
            .find(|c| c.key() == key)
            .cloned()
            .ok_or_else(|| anyhow!("pack '{}' has no check '{key}'", pack.name))?;
        let (improved, report) = refine_check(&args, &pack, &check, &rows, &kept[key], &provider, &mut telemetry)?;
        if let Some(better) = improved {
            pack.config.min_confidence.remove(key);
            pack.config.escalation_policy.remove(key);
            pack.config.wordings.retain(|w| w.key() != key);
            for c in pack.checks.iter_mut().filter(|c| c.key() == key) {
                *c = better.clone();
            }
        }
        reports.push(report);
    }

    fs::write(&args.out, toml::to_string_pretty(&pack)?).with_context(|| format!("writing {}", args.out.display()))?;
    let changed: Vec<&Value> = reports.iter().filter(|r| r["accepted"] == true).map(|r| &r["check"]).collect();
    Ok(json!({
        "pack": pack.name,
        "written_to": args.out,
        "changed": changed,
        "documents": documents,
        "checks": reports,
        "telemetry": telemetry.rounded(),
    }))
}

fn refine_check<P>(
    args: &RefineArgs,
    pack: &CascadePack,
    check: &CheckSpec,
    rows: &[Row],
    kept: &BTreeSet<String>,
    provider: &P,
    telemetry: &mut Telemetry,
) -> Result<(Option<CheckSpec>, Value)>
where
    P: DecisionProvider + FrontierProvider + Sync,
{
    let key = check.key();
    let (judge_rows, fit_rows): (Vec<Row>, Vec<Row>) =
        rows_for(rows, key).into_iter().partition(|r| kept.contains(r.group()));
    let mut decide = |check: &CheckSpec, rows: &[Row]| -> Result<Vec<Decision>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let node = NodeRef::Cascade(with_check(pack, check)?);
        let run = run_rows(&node, rows, provider, args.jobs, args.progress)?;
        telemetry.merge(&run.telemetry);
        Ok(run.decisions)
    };
    let count = |d: &[Decision]| d.iter().filter(|d| d.wrong()).count();

    let now = decide(check, &fit_rows)?;
    let errors_now = count(&now);
    let shown: BTreeSet<&str> = fit_rows.iter().map(Row::group).collect();
    let mut report = json!({
        "check": key,
        "accepted": false,
        "documents_shown": shown.len(),
        "documents_kept_back": kept.len(),
        "errors_on_shown_documents": errors_now,
    });
    if errors_now < MIN_ERRORS {
        report["outcome"] = json!(format!("fewer than {MIN_ERRORS} mistakes to learn from"));
        return Ok((None, report));
    }

    let texts: BTreeMap<String, &str> =
        fit_rows.iter().map(|r| (r.id.clone().unwrap_or_default(), r.input.as_str())).collect();
    let mut room = MAX_PROMPT_CHARS;
    let wrong = pick_examples(&now, &texts, true, MAX_WRONG_SHOWN, &mut room);
    let right = pick_examples(&now, &texts, false, MAX_RIGHT_SHOWN, &mut room);
    if wrong.is_empty() {
        report["outcome"] = json!("the documents are too long to show");
        return Ok((None, report));
    }
    let cfg = &pack.config;
    let model = args.model.clone().unwrap_or_else(|| cfg.frontier_model.clone());
    let reply = provider.generate(&FrontierRequest {
        model: model.clone(),
        input: refine_prompt(check, &wrong, &right, args.candidates).into(),
        thinking_level: Some(args.thinking.clone()),
        provider: cfg.frontier_provider.clone(),
        base_url: cfg.frontier_url.clone(),
        auth_env: cfg.frontier_auth_env.clone(),
    })?;
    let mut spent = Telemetry::default();
    spent.record_frontier(&model, &reply.usage);
    let proposals = parse_proposals(check, &reply.text, args.candidates);
    report["diagnosis"] = json!(proposals.diagnosis);
    report["dropped_proposals"] = json!(proposals.rejected);

    // Choose the best proposal on the shown documents, then test only that one.
    let mut best: Option<(usize, CheckSpec)> = None;
    let mut tried = Vec::new();
    for candidate in proposals.candidates {
        let errors = count(&decide(&candidate, &fit_rows)?);
        tried.push(json!({"errors_on_shown_documents": errors, "check": candidate}));
        if errors < best.as_ref().map_or(errors_now, |(e, _)| *e) {
            best = Some((errors, candidate));
        }
    }
    report["tried"] = json!(tried);
    let Some((_, best)) = best else {
        telemetry.merge(&spent);
        report["outcome"] = json!("no proposal made fewer mistakes");
        return Ok((None, report));
    };

    let before = decide(check, &judge_rows)?;
    let after = decide(&best, &judge_rows)?;
    telemetry.merge(&spent);
    let pairs: Vec<(String, bool, bool)> =
        before.iter().zip(&after).map(|(b, a)| (b.group.clone(), b.wrong(), a.wrong())).collect();
    let verdict: Verdict = judge(&pairs, ALPHA);
    report["accepted"] = json!(verdict.accepted);
    report["on_kept_back_documents"] = serde_json::to_value(&verdict)?;
    report["best"] = serde_json::to_value(&best)?;
    report["outcome"] = json!(if verdict.accepted {
        "accepted"
    } else if verdict.errors_after < verdict.errors_before {
        "better on the kept-back documents, but not by enough to be sure"
    } else {
        "no better on the kept-back documents"
    });
    Ok((verdict.accepted.then_some(best), report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_halves_get_their_share_of_a_rare_label() {
        let row = |doc: usize, label: &str| Row {
            id: None,
            group: Some(format!("doc{doc}")),
            input: String::new(),
            gold: BTreeMap::from([("k".to_string(), label.to_string())]),
            baseline: BTreeMap::new(),
            frontier: BTreeMap::new(),
            tool_outputs: BTreeMap::new(),
            checks: None,
        };
        let mut rows: Vec<Row> = (0..88).map(|i| row(i, "common")).collect();
        rows.extend((88..100).map(|i| row(i, "rare")));
        // A second text from the same document must stay on the same side.
        rows.push(row(90, "rare"));
        rows.push(Row { gold: BTreeMap::new(), ..row(500, "") });
        let kept = kept_back(&rows, "k");
        assert_eq!(kept.len(), 50);
        assert_eq!((88..100).filter(|i| kept.contains(&format!("doc{i}"))).count(), 6);
        assert!(!kept.contains("doc500"));
        assert_eq!(kept, kept_back(&rows, "k"));
    }
}
