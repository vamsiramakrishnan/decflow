//! `decflow sharpen`: find what a pack's questions leave open, and ask their author. If nobody
//! answers, keep three wordings that vote, and pass on the items on which they disagree.
use crate::dataset::{run_rows, Row};
use crate::eval_cli::load_eval_pack;
use crate::human_cli::read_file;
use anyhow::{bail, Result};
use decflow_core::{
    best_reading, most_divisive, parse_proposals, sharpen_prompt, CheckSpec, EscalationRule, FrontierProvider, FrontierRequest, NodeRef,
    Reading, Telemetry,
};
use decflow_providers::MultiFrontierProvider;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::PathBuf;

/// Items that the large model sees, and the most characters of each.
const SHOWN: usize = 8;
const SHOWN_CHARS: usize = 9000;
/// Versions to ask for in each of the two requests.
const VERSIONS: usize = 3;
/// Characters of an item that the author sees.
const ASKED_CHARS: usize = 1500;

#[derive(clap::Args)]
pub struct SharpenArgs {
    pack: PathBuf,
    /// Typical items. None of them needs a label.
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Every line is an item.
    #[arg(long, short)]
    lines: bool,
    /// The most items to ask you about, for each question. With 0, three wordings vote instead.
    #[arg(long, default_value_t = 2)]
    ask: usize,
    /// Items to try the questions on, spread over all that you name.
    #[arg(long, default_value_t = 40)]
    sample: usize,
}

/// `n` of them, evenly spread.
fn spread<T: Clone>(all: &[T], n: usize) -> Vec<T> {
    let n = n.min(all.len());
    (0..n).map(|i| all[i * all.len() / n].clone()).collect()
}

pub fn run(args: SharpenArgs) -> Result<()> {
    let NodeRef::Cascade(mut pack) = load_eval_pack(&args.pack)? else { bail!("sharpen needs a cascade pack") };
    let mut texts = Vec::new();
    for file in &args.files {
        match args.lines {
            true => texts.extend(fs::read_to_string(file)?.lines().map(String::from)),
            false => texts.push(read_file(file)?.text),
        }
    }
    texts.retain(|t| !t.trim().is_empty());
    let texts = spread(&texts, args.sample);
    if texts.len() < SHOWN {
        bail!("sharpen needs at least {SHOWN} texts, and there are {}", texts.len());
    }
    let provider = MultiFrontierProvider::from_env();
    let (config, mut cost, mut written) = (pack.config.clone(), Telemetry::default(), Telemetry::default());
    let mut trial = pack.clone();
    trial.config.wordings.clear();
    for check in pack.checks.iter_mut().filter(|c| matches!(c, CheckSpec::Noul { .. } | CheckSpec::PermutedChoice { .. })) {
        let key = check.key().to_string();
        let rows: Vec<Row> = texts.iter().map(|t| serde_json::from_value(serde_json::json!({"input": t, "gold": {&key: ""}}))).collect::<Result<_, _>>()?;
        // The small model alone: a large one would hide what the question leaves open.
        trial.config.escalation_policy = BTreeMap::from([(key.clone(), EscalationRule::Never)]);
        let mut read = |check: &CheckSpec| -> Result<(Reading, Vec<f64>)> {
            trial.checks = vec![check.clone()];
            let run = run_rows(&NodeRef::Cascade(trial.clone()), &rows, &provider, 16, false)?;
            cost.merge(&run.telemetry);
            let sure: Vec<f64> = run.decisions.iter().map(|d| d.confidence).collect();
            let answers = run.decisions.into_iter().map(|d| d.fast).collect();
            Ok((Reading { answers, sure: sure.iter().sum::<f64>() / sure.len() as f64 }, sure))
        };
        let (now, sure) = read(check)?;
        let mut torn: Vec<usize> = (0..texts.len()).collect();
        torn.sort_by(|a, b| sure[*a].total_cmp(&sure[*b]));
        let start: Vec<String> = texts.iter().map(|t| t.chars().take(SHOWN_CHARS).collect()).collect();
        let any = spread(&start, SHOWN);
        let any = any.iter().map(|t| (t.as_str(), None)).collect::<Vec<_>>();
        let torn: Vec<_> = torn[..SHOWN].iter().map(|i| (start[*i].as_str(), Some(now.answers[*i].clone()))).collect();
        let (mut versions, mut readings, mut firsts) = (vec![check.clone()], vec![now], Vec::new());
        for shown in [any, torn] {
            let reply = provider.generate(&FrontierRequest {
                model: config.frontier_model.clone(),
                input: sharpen_prompt(check, &shown, VERSIONS).into(),
                thinking_level: config.thinking_level.clone(),
                provider: config.frontier_provider.clone(),
                base_url: config.frontier_url.clone(),
                auth_env: config.frontier_auth_env.clone(),
            })?;
            written.record_frontier(&config.frontier_model, &reply.usage);
            firsts.push(versions.len());
            for version in parse_proposals(check, &reply.text, VERSIONS).candidates {
                readings.push(read(&version)?.0);
                versions.push(version);
            }
        }
        if versions.len() == 1 {
            bail!("{key}: the large model wrote no usable version of the question");
        }
        let labels: Vec<String> = check.allowed_labels().into_iter().map(String::from).collect();
        let (mut settled, mut skipped) = (BTreeMap::new(), Vec::new());
        while settled.len() + skipped.len() < args.ask {
            let Some((item, answers)) = most_divisive(&readings, &settled, &skipped) else { break };
            let text: String = texts[item].chars().take(ASKED_CHARS).collect();
            eprintln!("\n{text}\n\n{key}: versions of this question disagree here ({}). What is right?\nOne of {}, or Enter if none fits:", answers.join(" or "), labels.join(", "));
            let Some(answer) = answer(&labels)? else { break };
            if answer.is_empty() {
                eprintln!("{key}: its answers do not cover this item. Consider adding one.");
                skipped.push(item);
            } else {
                settled.insert(item, answer);
            }
        }
        if settled.is_empty() {
            if !skipped.is_empty() || most_divisive(&readings, &settled, &[]).is_none() {
                eprintln!("{key}: kept as it is, because {}", if skipped.is_empty() { "every version of it gives the same answers" } else { "no answer of yours fits" });
                continue;
            }
            pack.config.wordings.retain(|w| w.key() != key);
            pack.config.wordings.extend(firsts.iter().filter_map(|i| versions.get(*i).cloned()));
            eprintln!("{key}: nobody settled what it leaves open, so its wordings vote, and items on which they disagree go to the large model");
            continue;
        }
        let best = best_reading(&readings, &settled);
        let changed = readings[0].answers.iter().zip(&readings[best].answers).filter(|(a, b)| a != b).count();
        eprintln!("{key}: {changed} of {} answers change", texts.len());
        *check = versions.swap_remove(best);
        pack.config.wordings.retain(|w| w.key() != key);
        if best > 0 {
            // Chosen for the old question.
            pack.config.min_confidence.remove(&key);
            pack.config.escalation_policy.remove(&key);
        }
    }
    cost.merge(&written);
    eprintln!("cost: ${:.4}", cost.est_usd);
    println!("{}", toml::to_string_pretty(&pack)?);
    Ok(())
}

/// One label from stdin. Empty if none fits, `None` if nobody is there.
fn answer(labels: &[String]) -> Result<Option<String>> {
    loop {
        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let line = line.trim();
        if line.is_empty() || labels.iter().any(|l| l == line) {
            return Ok(Some(line.to_string()));
        }
        eprintln!("'{line}' is not one of {}:", labels.join(", "));
    }
}
