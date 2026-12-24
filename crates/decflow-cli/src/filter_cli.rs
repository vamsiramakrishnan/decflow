//! `is`, `pick` and `tag`: decisions as Unix filters.
use crate::config_cli::load_resolved;
use crate::dataset::run_node;
use crate::human_cli::load_inputs;
use anyhow::{anyhow, bail, Result};
use clap::Args;
use decflow_core::{CascadeConfig, CascadePack, CheckSpec, ConfigOverrides, EvidenceItem, NodeRef, ProvenanceLedger, Telemetry};
use decflow_providers::{GeminiProvider, MultiFrontierProvider};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Mutex};
use std::thread;

/// The key of the only check in an `is` or `pick` pack.
const ANSWER: &str = "answer";
/// Failures in a row after which the run stops, so a wrong key does not fail every item in turn.
const MAX_FAILURES: usize = 5;
const NO_MODEL: &str = "no model to ask. Set GEMINI_API_KEY, or name another model, for example:
  export DECFLOW_MODEL=ollama/llama3.3
  export DECFLOW_MODEL=claude-haiku-5-5   # with ANTHROPIC_API_KEY";

#[derive(Args)]
pub struct Items {
    /// Text files or pictures, each judged on its own. Without any, stdin is one item.
    files: Vec<PathBuf>,
    /// Judge every line on its own.
    #[arg(long, short)]
    lines: bool,
    /// Print every item as a line of JSON with its answer.
    #[arg(long)]
    json: bool,
    /// Items to judge at the same time.
    #[arg(long, short, default_value_t = 16)]
    jobs: usize,
}

pub enum Verb {
    Is(String),
    Pick(String, String),
    Tag(PathBuf),
}

struct Item {
    text: String,
    is_file: bool,
}

type Answers = BTreeMap<String, String>;
type Judged = (usize, Item, Result<(Answers, Telemetry)>);

/// Run and exit as grep does: 0 if something was yes (or answered), 1 if nothing was, 2 if anything failed.
pub fn exit(verb: Verb, items: Items, profile: Option<String>) -> ! {
    let code = run(verb, items, profile).unwrap_or_else(|e| {
        eprintln!("decflow: {e:#}");
        2
    });
    std::process::exit(code)
}

fn run(verb: Verb, items: Items, profile: Option<String>) -> Result<i32> {
    let node = build_pack(&verb, profile)?;
    let single = items.files.is_empty() && !items.lines;
    let queue = Mutex::new(open(items.files, items.lines)?.enumerate());
    let provider = MultiFrontierProvider::from_env();
    let (send, receive) = mpsc::channel::<Judged>();

    thread::scope(|s| {
        for _ in 0..items.jobs.max(1) {
            let (send, queue, node, provider) = (send.clone(), &queue, &node, &provider);
            s.spawn(move || loop {
                let Some((n, item)) = queue.lock().ok().and_then(|mut q| q.next()) else { return };
                let judged = judge(node, &item, provider);
                if send.send((n, item, judged)).is_err() {
                    return;
                }
            });
        }
        drop(send);

        let mut out = io::stdout().lock();
        let (mut waiting, mut next) = (BTreeMap::new(), 0);
        let (mut yes, mut failed, mut in_a_row) = (0, 0, 0);
        let mut spent = Telemetry::default();
        for (n, item, judged) in receive {
            waiting.insert(n, (item, judged));
            while let Some((item, judged)) = waiting.remove(&next) {
                next += 1;
                let answers = match judged {
                    Ok((answers, telemetry)) => {
                        spent.merge(&telemetry);
                        answers
                    }
                    Err(e) => {
                        let name = if item.is_file { item.text } else { format!("item {next}") };
                        eprintln!("decflow: {name}: {e:#}");
                        failed += 1;
                        in_a_row += 1;
                        if in_a_row == MAX_FAILURES {
                            bail!("stopped after {MAX_FAILURES} failures in a row");
                        }
                        continue;
                    }
                };
                in_a_row = 0;
                let answer = answers.get(ANSWER).cloned().unwrap_or_default();
                let no = matches!(verb, Verb::Is(_)) && answer == "no";
                yes += usize::from(!no);
                let line = match &verb {
                    _ if items.json => with_answers(&item, answers),
                    Verb::Tag(_) => with_answers(&item, answers),
                    _ if single => answer,
                    Verb::Is(_) if no => continue,
                    Verb::Is(_) => item.text,
                    Verb::Pick(..) => format!("{answer}\t{}", item.text),
                };
                if writeln!(out, "{line}").is_err() {
                    return Ok(0);
                }
            }
        }
        if !single && io::stderr().is_terminal() {
            eprintln!("{next} items, {yes} matched, {failed} failed, about ${:.4}", spent.est_usd);
        }
        Ok(if failed > 0 { 2 } else { i32::from(yes == 0) })
    })
}

fn build_pack(verb: &Verb, profile: Option<String>) -> Result<NodeRef> {
    let mut node = match verb {
        Verb::Is(question) => one_check(CheckSpec::Noul {
            key: ANSWER.into(),
            instructions: question.clone(),
            threshold: 0.5,
        }),
        Verb::Pick(question, labels) => one_check(CheckSpec::PermutedChoice {
            key: ANSWER.into(),
            instructions: question.clone(),
            criteria: labels.split(',').map(|l| l.split_once('=').unwrap_or((l, l))).map(|(l, m)| (l.trim().into(), m.trim().into())).collect(),
            n_orders: 3,
            seed: 42,
            tension_pos_instructions: None,
            tension_neg_instructions: None,
            tension_threshold: None,
            tension_only: true,
        }),
        Verb::Tag(pack) => crate::load_pack(pack)?,
    };
    let config = match &mut node {
        NodeRef::Cascade(p) => &mut p.config,
        NodeRef::Dag(p) => &mut p.config,
        _ => bail!("tag needs a cascade or dag pack"),
    };
    let no_fast_model = GeminiProvider::from_env().is_err();
    if no_fast_model || !matches!(verb, Verb::Tag(_)) {
        use_settings(config, profile)?;
    }
    if no_fast_model {
        if config.frontier_provider.is_none() && config.frontier_model.starts_with("gemini-") {
            bail!(NO_MODEL);
        }
        // The large model answers everything.
        config.bypass_above_chars = Some(0);
    }
    if let NodeRef::Cascade(p) = &node {
        p.validate().map_err(|e| anyhow!(e))?;
    }
    Ok(node)
}

fn one_check(check: CheckSpec) -> NodeRef {
    NodeRef::Cascade(CascadePack { name: "filter".into(), description: String::new(), config: CascadeConfig::default(), checks: vec![check] })
}

fn use_settings(config: &mut CascadeConfig, active_profile: Option<String>) -> Result<()> {
    let (_, _, settings) = load_resolved(&ConfigOverrides { active_profile, ..Default::default() })?;
    config.decision_model = settings.decision_model.value;
    config.frontier_model = settings.frontier_model.value;
    // "gemini" is only the default: the model's name decides.
    config.frontier_provider = Some(settings.frontier_provider.value).filter(|p| p != "gemini");
    config.frontier_url = settings.frontier_url.value;
    config.frontier_auth_env = settings.frontier_auth_env.value;
    Ok(())
}

fn open(files: Vec<PathBuf>, lines: bool) -> Result<Box<dyn Iterator<Item = Item> + Send>> {
    if let Some(f) = files.iter().find(|f| !f.is_file()) {
        bail!("{}: no such file", f.display());
    }
    if files.is_empty() && io::stdin().is_terminal() {
        bail!("nothing to judge: name some files, or pipe text in");
    }
    if !files.is_empty() && !lines {
        return Ok(Box::new(files.into_iter().map(|f| Item { text: f.display().to_string(), is_file: true })));
    }
    if !lines {
        let mut text = String::new();
        io::stdin().read_to_string(&mut text)?;
        if text.trim().is_empty() {
            bail!("nothing to judge: stdin is empty");
        }
        return Ok(Box::new(std::iter::once(Item { text, is_file: false })));
    }
    let sources: Vec<Box<dyn Read + Send>> = if files.is_empty() {
        vec![Box::new(io::stdin())]
    } else {
        files.iter().map(|f| Ok(Box::new(File::open(f)?) as Box<dyn Read + Send>)).collect::<io::Result<_>>()?
    };
    let lines = sources.into_iter().flat_map(|s| BufReader::new(s).split(b'\n')).map_while(Result::ok);
    let text = lines.map(|l| String::from_utf8_lossy(&l).trim_end_matches('\r').to_string());
    Ok(Box::new(text.filter(|t| !t.trim().is_empty()).map(|text| Item { text, is_file: false })))
}

fn judge(node: &NodeRef, item: &Item, provider: &MultiFrontierProvider) -> Result<(Answers, Telemetry)> {
    let mut ledger = ProvenanceLedger::new();
    if item.is_file {
        for evidence in load_inputs(std::slice::from_ref(&item.text))?.1 {
            ledger.add_evidence(evidence);
        }
    } else {
        ledger.add_evidence(EvidenceItem::new("item", item.text.as_str()));
    }
    let (outcomes, telemetry) = run_node(node, &mut ledger, provider)?;
    let answers = outcomes.into_iter().map(|(key, o)| match o.answer() {
        Some(a) => Ok((key, a.to_string())),
        None => Err(anyhow!("the model gave no valid answer to '{key}'")),
    });
    Ok((answers.collect::<Result<_>>()?, telemetry))
}

/// The item as JSON with its answers added. A line that is already a JSON object keeps its fields.
fn with_answers(item: &Item, answers: Answers) -> String {
    let mut record = serde_json::from_str::<Map<String, Value>>(&item.text).unwrap_or_else(|_| {
        Map::from_iter([(if item.is_file { "file" } else { "text" }.to_string(), json!(item.text))])
    });
    record.extend(answers.into_iter().map(|(k, a)| (k, json!(a))));
    Value::Object(record).to_string()
}
