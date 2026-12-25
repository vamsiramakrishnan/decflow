//! `draft`: from a request in plain words to a pack. `do`: from a request to the command that fulfils it.
use crate::config_cli::load_resolved;
use crate::filter_cli::{self, pick_one, use_settings, Items, Verb};
use crate::human_cli::{exec_ask, read_file};
use crate::work::{self, Limits};
use crate::links;
use anyhow::{anyhow, bail, Result};
use decflow_core::{CascadeConfig, CascadePack, CheckSpec, ConfigOverrides, NodeRef, FrontierProvider, FrontierRequest, Input, ProvenanceLedger};
use decflow_providers::MultiFrontierProvider;
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::process;

/// Characters of each text sample that the model sees.
const SAMPLE_CHARS: usize = 8000;
const KIND: &str = "Somebody has a pile of items (texts, documents, pictures, recordings) and makes this request. What is needed to fulfil it?";
const COVERED: &str = "Somebody asks this about each item in a pile. Which list of questions gives them what they ask for?";
const HOW: &str = r#"Turn the request below into a list of questions with a fixed set of answers. A small, fast model will answer them about each item on its own. It sees one item and the questions, nothing else. Reply with TOML only, in this form:

name = "short_name"
description = "One sentence."

[[checks]]
kind = "noul"                 # yes or no
key = "wants_refund"
instructions = "Does the customer ask for their money back? A complaint alone is not enough."

[[checks]]
kind = "permuted_choice"      # exactly one label
key = "team"
instructions = "Which team should answer?"
criteria = { billing = "charges, invoices, refunds", support = "something is broken", other = "none of these" }

Rules:
- Ask only what the request needs. One thing per question. Usually one to five questions.
- Say what counts and what does not wherever two people could disagree.
- If the request names the labels, use exactly those, word for word, and add none. Quote a label that is not a plain word.
- If the request names no labels, choose sensible ones yourself, from the typical items if there are any, and add `other` unless they cover every case. That is never a reason to refuse.
- For an amount or a degree, use ranges as labels.
- If a part of the request has no fixed set of answers (writing, summing up, extracting free text, arithmetic, comparing items with each other), leave it out and say so in a `#` comment on the first line.
- If nothing is left, reply with one line: CANNOT: and the reason."#;

/// Where `do` keeps the packs it drafts. Each one is a route for later requests.
const SAVED: &str = ".decflow/packs";

/// Let the decision model choose the command for a request, then run it.
pub fn run_request(request: String, mut items: Items, limits: Limits, profile: Option<String>) -> Result<()> {
    items.files.extend(links::in_text(&request));
    let kinds = BTreeMap::from([
        ("keep", "One yes-or-no question about each item. Also: find, show or keep the items that meet one condition."),
        ("drop", "Leave out, hide, remove or skip the items that meet one condition."),
        ("questions", "Give each item a label, a rating, a kind, a topic or a group, or answer several questions about each item."),
        ("act", "Something must be looked up, sent or changed in another system, or files or programs must be written, changed, fixed or run."),
        ("writing", "Something must be written, worked out or copied out: a text, a summary, a translation, a reply, an explanation, names, a sum, extracted details."),
    ].map(|(route, means)| (route.to_string(), means.to_string())));
    let mut route = pick_one(KIND.into(), kinds, &request, profile.clone())?;
    // A saved pack may already hold what looks like something to work out.
    if route == "questions" || route == "writing" {
        let mut packs = saved_packs()?;
        if !packs.is_empty() {
            packs.insert(route, "No list does: the request asks for something that none of them answers.".into());
            route = pick_one(COVERED.into(), packs, &request, profile.clone())?;
        }
    }
    if limits.check.is_some() {
        route = "act".into();
    }
    let (told, verb) = match route.as_str() {
        "act" => process::exit(if work::run(&request, &items, &limits, saved_packs()?, profile)? { 0 } else { 1 }),
        "keep" => (format!("is \"{request}\""), Verb::Is(request, false)),
        "drop" => {
            let question = format!("Is this item one of those that this request is about? It does not matter what should happen to them. Request: {request}");
            (format!("is --not \"{question}\""), Verb::Is(question, true))
        }
        "writing" => {
            eprintln!("decflow: ask \"{request}\"");
            let (_, _, settings) = load_resolved(&ConfigOverrides { active_profile: profile, ..Default::default() })?;
            let files: Vec<String> = items.files.iter().map(|f| f.display().to_string()).collect();
            return exec_ask(&request, &files, &settings, &Default::default(), items.json);
        }
        "questions" => {
            if items.files.is_empty() && io::stdin().is_terminal() {
                bail!("nothing to judge: name some files, or pipe text in");
            }
            let samples = &items.files[..items.files.len().min(2)];
            let (text, pack) = write_pack(&request, samples, profile.clone())?;
            let name: String = pack.name.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
            let free = (1..).map(|n| if n == 1 { format!("{SAVED}/{name}.toml") } else { format!("{SAVED}/{name}_{n}.toml") });
            let path = free.into_iter().find(|p| !Path::new(p).exists()).unwrap_or_default();
            fs::create_dir_all(SAVED)?;
            fs::write(&path, text + "\n")?;
            (format!("tag {path}   (new: read it, correct it, it will be used again)"), Verb::Tag(path.into()))
        }
        saved => (format!("tag {saved}"), Verb::Tag(saved.into())),
    };
    eprintln!("decflow: {told}");
    filter_cli::exit(verb, items, profile)
}

/// The saved packs, and what each one asks.
fn saved_packs() -> Result<BTreeMap<String, String>> {
    let mut packs = BTreeMap::new();
    for file in fs::read_dir(SAVED).into_iter().flatten().flatten() {
        let path = file.path();
        if path.extension().is_none_or(|e| e != "toml") {
            continue; // lessons and older versions, from `teach`
        }
        let NodeRef::Cascade(pack) = crate::load_pack(&path)? else { continue };
        // The folder may be somebody else's, and nobody named this pack.
        if pack.config.frontier_url.is_some() || pack.config.frontier_auth_env.is_some() {
            eprintln!("decflow: skipped {}: it names its own server or key", path.display());
            continue;
        }
        let asks: Vec<String> = pack.checks.iter().map(|check| match check {
            CheckSpec::PermutedChoice { instructions, criteria, .. } => {
                format!("{instructions} ({})", criteria.keys().cloned().collect::<Vec<_>>().join(", "))
            }
            CheckSpec::Noul { instructions, .. } => instructions.clone(),
            _ => check.key().to_string(),
        }).collect();
        packs.insert(path.display().to_string(), asks.join(" "));
    }
    Ok(packs)
}

pub fn run(request: &str, samples: &[PathBuf], profile: Option<String>) -> Result<()> {
    println!("{}", write_pack(request, samples, profile)?.0);
    Ok(())
}

fn write_pack(request: &str, samples: &[PathBuf], profile: Option<String>) -> Result<(String, CascadePack)> {
    let mut config = CascadeConfig::default();
    use_settings(&mut config, profile)?;
    let mut input = Input::from(format!("{HOW}\n\nREQUEST:\n{request}\n"));
    if !samples.is_empty() {
        let mut ledger = ProvenanceLedger::new();
        for path in samples {
            let mut sample = read_file(path)?;
            sample.text = sample.text.chars().take(SAMPLE_CHARS).collect();
            ledger.add_evidence(sample);
        }
        input.push_text("\nTYPICAL ITEMS, only to show what they look like:\n");
        input.append(ledger.render_input());
    }
    let provider = MultiFrontierProvider::from_env();
    let mut mistake = String::new();
    for _ in 0..2 {
        let reply = provider.generate(&FrontierRequest {
            model: config.frontier_model.clone(),
            input: input.clone(),
            thinking_level: config.thinking_level.clone(),
            provider: config.frontier_provider.clone(),
            base_url: config.frontier_url.clone(),
            auth_env: config.frontier_auth_env.clone(),
        })?;
        let pack = reply.text.trim().trim_start_matches("```toml").trim_matches('`').trim();
        if let Some(reason) = pack.strip_prefix("CANNOT:") {
            bail!("no fixed set of answers fits this:{reason}\nFor an answer in words, use `decflow ask`.");
        }
        match toml::from_str::<CascadePack>(pack).map_err(|e| e.to_string()).and_then(|p| p.validate().map(|()| p)) {
            Ok(parsed) => return Ok((pack.to_string(), parsed)),
            Err(e) => mistake = e,
        }
        input.push_text(&format!("\n\nYou replied:\n{pack}\n\nThat has a mistake: {mistake}\nReply with the corrected TOML only."));
    }
    Err(anyhow!("the model wrote no valid pack: {mistake}"))
}
