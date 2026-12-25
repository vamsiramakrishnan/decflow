//! `is`, `pick` and `tag`: decisions as Unix filters.
use crate::config_cli::load_resolved;
use crate::dataset::run_node;
use crate::human_cli::{files_in, read_file};
use anyhow::{anyhow, bail, Context, Error, Result};
use clap::Args;
use decflow_core::{locate, CascadeConfig, CascadePack, CheckSpec, ConfigOverrides, EvidenceItem, NodeRef, Place, ProvenanceLedger, ProviderError, Telemetry};
use decflow_providers::{ConfigStore, GeminiProvider, Memory, MultiFrontierProvider, Together};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, ErrorKind, IsTerminal, Read, Write};
use std::iter::{from_fn, once};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::mpsc::{self, Receiver};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

/// The key of the only check in an `is` or `pick` pack.
const ANSWER: &str = "answer";
/// Items that `--estimate` tries.
const TRIED: usize = 50;
/// Failed model calls in a row after which the run stops, so a wrong key does not fail every item in turn.
const MAX_FAILURES: usize = 5;
const NO_MODEL: &str = "no model to ask. Set GEMINI_API_KEY, or name another model, for example:
  export DECFLOW_MODEL=ollama/llama3.3
  export DECFLOW_MODEL=claude-haiku-5-5   # with ANTHROPIC_API_KEY";

#[derive(Args)]
pub struct Items {
    /// Text files, pictures, or folders of them. Each file is judged on its own. Without any, stdin is one item and only its answer is printed.
    pub files: Vec<PathBuf>,
    /// Judge every line on its own.
    #[arg(long, short)]
    lines: bool,
    /// Print every item as a line of JSON with its answer.
    #[arg(long)]
    pub json: bool,
    /// Add how sure the small model was, from 0 to 1, as `sure`. With several questions, the least sure of them. Implies --json.
    #[arg(long)]
    sure: bool,
    /// Show the line of each file that gives its answer, as grep does. Reads each file twice.
    #[arg(long = "where")]
    place: bool,
    /// Try 50 items, and say what all of them would cost and how long they would take.
    #[arg(long)]
    estimate: bool,
    /// Ask again about items that have an answer from before.
    #[arg(long)]
    fresh: bool,
    /// Items to judge at the same time.
    #[arg(long, short, default_value_t = 16)]
    jobs: usize,
    /// Judge up to this many short texts in one call. Several times faster, but a model then sees
    /// other items beside the one it judges.
    #[arg(long, default_value_t = 1)]
    batch: usize,
}

pub enum Verb {
    /// A question, and whether the items that are not a yes are wanted.
    Is(String, bool),
    Pick(String, String),
    Tag(PathBuf),
}

struct Item {
    text: String,
    is_file: bool,
}

struct Job {
    verb: Verb,
    node: NodeRef,
    json: bool,
    sure: bool,
    place: bool,
    /// One piped text: print its answer alone.
    single: bool,
    provider: Memory<Together<MultiFrontierProvider>>,
}

struct Judged {
    /// The answer, if the pack asks one question.
    answer: String,
    line: Option<String>,
    matched: bool,
    cost: Telemetry,
}

/// Run and exit as grep does: 0 if something was yes (or answered), 1 if nothing was, 2 if anything failed.
pub fn exit(verb: Verb, items: Items, profile: Option<String>) -> ! {
    let node = build_pack(&verb, profile).unwrap_or_else(|e| fail(e));
    let single = items.files.is_empty() && !items.lines;
    if items.files.is_empty() && io::stdin().is_terminal() {
        fail(anyhow!("nothing to judge: name some files, or pipe text in"));
    }
    if items.place && !matches!(node, NodeRef::Cascade(_)) {
        fail(anyhow!("--where needs a cascade pack"));
    }
    let provider = provider(items.batch, items.jobs, !items.fresh && !items.estimate);
    let job = Job { verb, node, json: items.json || items.sure, sure: items.sure, place: items.place, single, provider };
    if items.estimate {
        estimate(&job, items).unwrap_or_else(|e| fail(e));
        process::exit(0);
    }
    let queue = Mutex::new(open(items.files, items.lines).enumerate());
    let (send, receive) = mpsc::channel();
    thread::scope(|s| {
        for _ in 0..items.jobs.max(1) * items.batch.clamp(1, 20) {
            let (send, queue, job) = (send.clone(), &queue, &job);
            s.spawn(move || loop {
                let Some((n, item)) = queue.lock().ok().and_then(|mut q| q.next()) else { return };
                let judged = item.and_then(|i| job.judge(&i).with_context(|| format!("item {} ({:.60})", n + 1, i.text)));
                if send.send((n, judged)).is_err() {
                    return;
                }
            });
        }
        drop(send);
        // Not after the scope: a worker may still be waiting for the next line of a quiet stream.
        process::exit(print(receive, single).unwrap_or_else(|e| fail(e)))
    })
}

/// The same for a caller that holds its items already: a line of JSON, or what went wrong, for each.
pub fn answer_all(question: String, labels: Option<String>, texts: Vec<String>, files: Vec<String>) -> Result<String> {
    let verb = labels.map_or(Verb::Is(question.clone(), false), |l| Verb::Pick(question, l));
    let node = build_pack(&verb, None)?;
    let job = Job { verb, node, json: true, sure: false, place: false, single: false, provider: provider(1, 16, true) };
    let items = texts.into_iter().map(|text| Item { text, is_file: false });
    let items: Vec<Item> = items.chain(files.into_iter().map(|text| Item { text, is_file: true })).collect();
    let line = |item: &Item| match job.judge(item) {
        Ok(j) => j.line.unwrap_or_default(),
        Err(e) => json!({"item": item.text, "error": format!("{e:#}")}).to_string(),
    };
    let mut lines = Vec::with_capacity(items.len());
    for some in items.chunks(16) {
        thread::scope(|s| {
            let running: Vec<_> = some.iter().map(|item| s.spawn(|| line(item))).collect();
            lines.extend(running.into_iter().filter_map(|r| r.join().ok()));
        });
    }
    Ok(lines.join("\n"))
}

/// Which of `options`, a map from name to meaning, fits the text.
pub fn pick_one(question: String, options: BTreeMap<String, String>, text: &str, profile: Option<String>) -> Result<String> {
    let node = set_models(one_choice(question, options), true, profile)?;
    let job = Job { verb: Verb::Pick(String::new(), String::new()), node, json: false, sure: false, place: false, single: true, provider: provider(1, 16, true) };
    Ok(job.judge(&Item { text: text.into(), is_file: false })?.line.unwrap_or_default())
}

/// Asks the models, and keeps every answer.
fn provider(batch: usize, jobs: usize, recall: bool) -> Memory<Together<MultiFrontierProvider>> {
    let kept = ConfigStore::default_open().root().join("answers");
    Memory::new(Together::new(MultiFrontierProvider::from_env(), batch, jobs), kept, recall)
}

/// Judge a random sample, and work out from it what all items would take.
fn estimate(job: &Job, items: Items) -> Result<()> {
    let size = |i: &Item| if i.is_file { fs::metadata(&i.text).map_or(0, |m| m.len()) } else { i.text.len() as u64 };
    let (mut tried, mut count, mut bytes, mut unread) = (Vec::with_capacity(TRIED), 0u64, 0, 0);
    let mut dice = 0x9E37_79B9_7F4A_7C15u64;
    for item in open(items.files, items.lines) {
        let Ok(item) = item.map_err(|e| eprintln!("decflow: {e:#}")) else { unread += 1; continue };
        (count, bytes) = (count + 1, bytes + size(&item));
        // Every item is equally likely to stay in the sample.
        dice ^= dice << 13;
        dice ^= dice >> 7;
        dice ^= dice << 17;
        match (dice % count) as usize {
            _ if tried.len() < TRIED => tried.push(item),
            place if place < TRIED => tried[place] = item,
            _ => {}
        }
    }
    let (queue, done) = (Mutex::new(tried.iter()), Mutex::new(Vec::new()));
    thread::scope(|s| {
        for _ in 0..items.jobs.max(1) {
            s.spawn(|| loop {
                let Some(item) = queue.lock().ok().and_then(|mut q| q.next()) else { return };
                let start = Instant::now();
                let judged = job.judge(item).with_context(|| item.text.chars().take(60).collect::<String>());
                let Ok(mut done) = done.lock() else { return };
                done.push((size(item), start.elapsed().as_secs_f64(), judged));
                if io::stderr().is_terminal() {
                    eprint!("\rtried {} ", done.len());
                }
            });
        }
    });
    if io::stderr().is_terminal() {
        eprintln!();
    }
    let (mut each, mut read, mut answers) = (Vec::new(), 0, BTreeMap::new());
    for (size, took, judged) in done.into_inner().unwrap_or_default() {
        match judged {
            Ok(j) => {
                read += size;
                each.push((size as f64, j.cost.est_usd, took));
                *answers.entry(j.answer).or_insert(0) += 1;
            }
            Err(e) => {
                eprintln!("decflow: {e:#}");
                unread += 1;
            }
        }
    }
    if read == 0 {
        bail!("no item could be judged");
    }
    // Cost and time grow with the text that is read. The time is the work of all items, shared by
    // the jobs. The few items that a large model reads cost far more than the others, so the
    // total is uncertain by as much as the items differ: two standard errors are added.
    let scale = bytes as f64 / read as f64;
    let total = |of: &dyn Fn(&(f64, f64, f64)) -> f64| {
        let sum: f64 = each.iter().map(of).sum();
        let spread: f64 = each.iter().map(|i| (of(i) - sum * i.0 / read as f64).powi(2)).sum();
        (sum * scale, (sum + 2.0 * spread.sqrt()) * scale)
    };
    let (spent, jobs): (f64, _) = (each.iter().map(|i| i.1).sum(), items.jobs.clamp(1, count as usize) as f64);
    let ((usd, usd_most), (work, work_most)) = (total(&|i| i.1), total(&|i| i.2 / jobs));
    let answers: Vec<String> = answers.iter().filter(|(a, _)| !a.is_empty()).map(|(a, n)| format!("{n} {a}")).collect();
    println!("{count} items, {:.1} MB", bytes as f64 / 1e6);
    println!("all of them: about ${:.2} and {}, probably under ${:.2} and {}", usd.max(0.01), time(work), usd_most.max(0.01), time(work_most));
    println!("tried {}: ${spent:.4}{}", tried.len(), if answers.is_empty() { String::new() } else { format!(", {}", answers.join(", ")) });
    if unread > 0 {
        println!("{unread} could not be read");
    }
    Ok(())
}

fn time(seconds: f64) -> String {
    match seconds {
        s if s < 90.0 => format!("{:.0} seconds", s.max(1.0)),
        s if s < 5400.0 => format!("{:.0} minutes", s / 60.0),
        s => format!("{:.1} hours", s / 3600.0),
    }
}

fn fail(e: Error) -> ! {
    eprintln!("decflow: {e:#}");
    process::exit(2)
}

fn print(judged: Receiver<(usize, Result<Judged>)>, single: bool) -> Result<i32> {
    let mut out = io::stdout().lock();
    let (mut waiting, mut next) = (BTreeMap::new(), 0);
    let (mut matched, mut failed, mut in_a_row) = (0, 0, 0);
    let mut spent = Telemetry::default();
    let show = !single && io::stderr().is_terminal() && !io::stdout().is_terminal();
    for (n, judged) in judged {
        waiting.insert(n, judged);
        while let Some(judged) = waiting.remove(&next) {
            next += 1;
            if show && next % 20 == 0 {
                eprint!("\r{next} items, about ${:.4} ", spent.est_usd);
            }
            match judged {
                Ok(j) => {
                    in_a_row = 0;
                    matched += usize::from(j.matched);
                    spent.merge(&j.cost);
                    match j.line.map_or(Ok(()), |line| writeln!(out, "{line}")) {
                        Err(e) if e.kind() == ErrorKind::BrokenPipe => return Ok(if failed > 0 { 2 } else { 0 }),
                        written => written.context("writing the output")?,
                    }
                }
                Err(e) => {
                    eprintln!("decflow: {e:#}");
                    failed += 1;
                    in_a_row += usize::from(e.is::<ProviderError>());
                    if in_a_row == MAX_FAILURES {
                        bail!("stopped after {MAX_FAILURES} failures in a row");
                    }
                }
            }
        }
    }
    if !single && io::stderr().is_terminal() {
        eprintln!("{next} items, {matched} matched, {failed} failed, about ${:.4}", spent.est_usd);
    }
    Ok(if failed > 0 { 2 } else { i32::from(matched == 0) })
}

fn build_pack(verb: &Verb, profile: Option<String>) -> Result<NodeRef> {
    let node = match verb {
        Verb::Is(question, _) => one_check(CheckSpec::Noul {
            key: ANSWER.into(),
            instructions: question.clone(),
            threshold: 0.5,
        }),
        Verb::Pick(question, labels) => one_choice(question.clone(), parse_labels(labels)?),
        Verb::Tag(pack) => crate::load_pack(pack)?,
    };
    set_models(node, !matches!(verb, Verb::Tag(_)), profile)
}

/// A pack from a file names its models. One made here takes them from the settings.
fn set_models(mut node: NodeRef, from_settings: bool, profile: Option<String>) -> Result<NodeRef> {
    let config = match &mut node {
        NodeRef::Cascade(p) => &mut p.config,
        NodeRef::Dag(p) => &mut p.config,
        _ => bail!("tag needs a cascade or dag pack"),
    };
    let no_fast_model = GeminiProvider::from_env().is_err();
    if no_fast_model || from_settings {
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

fn one_choice(instructions: String, criteria: BTreeMap<String, String>) -> NodeRef {
    one_check(CheckSpec::PermutedChoice {
        key: ANSWER.into(),
        instructions,
        criteria,
        n_orders: 3,
        seed: 42,
        tension_pos_instructions: None,
        tension_neg_instructions: None,
        tension_threshold: None,
        tension_only: true,
    })
}

fn parse_labels(labels: &str) -> Result<BTreeMap<String, String>> {
    let mut criteria = BTreeMap::new();
    for part in labels.split(',') {
        let (label, meaning) = part.split_once('=').unwrap_or((part, part));
        let label = label.trim();
        if label.is_empty() || criteria.insert(label.to_string(), meaning.trim().to_string()).is_some() {
            bail!("the label '{label}' is empty or given twice. Commas separate labels, so a meaning cannot hold one");
        }
    }
    Ok(criteria)
}

fn one_check(check: CheckSpec) -> NodeRef {
    NodeRef::Cascade(CascadePack { name: "filter".into(), description: String::new(), config: CascadeConfig::default(), checks: vec![check] })
}

pub fn use_settings(config: &mut CascadeConfig, active_profile: Option<String>) -> Result<()> {
    let (_, _, settings) = load_resolved(&ConfigOverrides { active_profile, ..Default::default() })?;
    config.decision_model = settings.decision_model.value;
    config.frontier_model = settings.frontier_model.value;
    // "gemini" is only the default: the model's name decides.
    config.frontier_provider = Some(settings.frontier_provider.value).filter(|p| p != "gemini");
    config.frontier_url = settings.frontier_url.value;
    config.frontier_auth_env = settings.frontier_auth_env.value;
    Ok(())
}

fn open(files: Vec<PathBuf>, lines: bool) -> Box<dyn Iterator<Item = Result<Item>> + Send> {
    let file = |f: Result<PathBuf>| f.map(|f| Item { text: f.display().to_string(), is_file: true });
    let files_of = |files: Vec<PathBuf>| files.into_iter().flat_map(files_in);
    match (files.is_empty(), lines) {
        (false, false) => Box::new(files_of(files).map(file)),
        (false, true) => Box::new(files_of(files).flat_map(|f| match f.and_then(|f| File::open(&f).map(|open| (open, f.display().to_string())).with_context(|| f.display().to_string())) {
            Ok((open, name)) => read_lines(open, name),
            Err(e) => Box::new(once(Err(e))),
        })),
        (true, true) => read_lines(io::stdin(), "stdin".into()),
        (true, false) => Box::new(once(io::read_to_string(io::stdin()).context("stdin").map(|text| Item { text, is_file: false }))),
    }
}

/// The lines that are not blank. Reading stops at the first error, which is the last thing returned.
fn read_lines(source: impl Read + Send + 'static, name: String) -> Box<dyn Iterator<Item = Result<Item>> + Send> {
    let mut lines = BufReader::new(source).split(b'\n');
    let mut broken = false;
    let lines = from_fn(move || if broken { None } else { lines.next().inspect(|l| broken = l.is_err()) });
    Box::new(lines.map(move |l| l.with_context(|| name.clone())).filter_map(|l| match l {
        Ok(l) => {
            let text = String::from_utf8_lossy(&l).trim_start_matches('\u{feff}').trim_end_matches('\r').to_string();
            (!text.trim().is_empty()).then_some(Ok(Item { text, is_file: false }))
        }
        Err(e) => Some(Err(e)),
    }))
}

impl Job {
    fn judge(&self, item: &Item) -> Result<Judged> {
        let evidence = if item.is_file { read_file(Path::new(&item.text))? } else { EvidenceItem::new("item", item.text.as_str()) };
        if evidence.text.trim().is_empty() {
            bail!("nothing in it to judge");
        }
        let mut ledger = ProvenanceLedger::new();
        ledger.add_evidence(evidence);
        let (outcomes, mut cost) = run_node(&self.node, &mut ledger, &self.provider)?;
        let mut answers = BTreeMap::new();
        let mut sure = f64::NAN;
        for (key, o) in outcomes {
            sure = sure.min(o.scores.get("confidence").copied().unwrap_or(0.0));
            let Some(answer) = o.answer() else {
                bail!("no valid answer to '{key}': {}", o.unresolved_reason.unwrap_or_default());
            };
            answers.insert(key, answer.to_string());
        }
        let answer = answers.get(ANSWER).cloned().unwrap_or_default();
        let matched = match self.verb {
            Verb::Is(_, not) => (answer == "yes") != not,
            _ => true,
        };
        let places = if self.place && item.is_file && matched { self.places(&ledger, &answers, &mut cost)? } else { BTreeMap::new() };
        let mut answers: BTreeMap<_, _> = answers.into_iter().map(|(k, a)| (k, json!(a))).collect();
        if self.sure && answers.insert("sure".into(), json!((sure * 100.0).round() / 100.0)).is_some() {
            bail!("the pack has a question called 'sure'");
        }
        let place = places.get(ANSWER);
        let found = if matches!(self.verb, Verb::Tag(_)) { json!(places) } else { json!(place) };
        if self.place && answers.insert("where".into(), found).is_some() {
            bail!("the pack has a question called 'where'");
        }
        let shown = place.map_or(item.text.clone(), |p| {
            let words: Vec<&str> = p.passage.split_whitespace().collect();
            format!("{}:{}: {:.200}", item.text, p.line, words.join(" "))
        });
        let line = match self.verb {
            _ if self.json => Some(with_answers(item, answers)?),
            Verb::Tag(_) => Some(with_answers(item, answers)?),
            _ if self.single => Some(answer.clone()),
            Verb::Is(..) => matched.then_some(shown),
            Verb::Pick(..) => Some(format!("{answer}\t{shown}")),
        };
        Ok(Judged { answer, line, matched, cost })
    }

    /// Where the text shows each answer. A picture, or an answer that nothing in the text shows, has no place.
    fn places(&self, ledger: &ProvenanceLedger, answers: &BTreeMap<String, String>, cost: &mut Telemetry) -> Result<BTreeMap<String, Place>> {
        let (NodeRef::Cascade(pack), Some(item)) = (&self.node, ledger.evidence().first()) else { return Ok(BTreeMap::new()) };
        let mut places = BTreeMap::new();
        for check in pack.checks.iter().filter(|_| !ledger.has_images()) {
            let answer = answers.get(check.key()).map_or("", String::as_str);
            if let Some(place) = locate(&item.text, &check.full_question(), answer, &pack.config, &self.provider, cost)? {
                places.insert(check.key().to_string(), place);
            }
        }
        Ok(places)
    }
}

/// The item as JSON with its answers added. A line that is already a JSON object is kept as it was written.
fn with_answers(item: &Item, answers: BTreeMap<String, Value>) -> Result<String> {
    let name = if item.is_file { "file" } else { "text" };
    let (written, fields) = match serde_json::from_str::<Map<String, Value>>(&item.text) {
        Ok(fields) => (item.text.trim().to_string(), fields),
        Err(_) => (json!({ name: item.text }).to_string(), Map::from_iter([(name.to_string(), Value::Null)])),
    };
    if let Some(key) = answers.keys().find(|k| fields.contains_key(*k)) {
        bail!("it already has a field '{key}'");
    }
    let comma = if fields.is_empty() || answers.is_empty() { "" } else { "," };
    let answers = json!(answers).to_string();
    Ok(format!("{}{comma}{}", &written[..written.len() - 1], &answers[1..]))
}
