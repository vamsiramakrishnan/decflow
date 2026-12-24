//! `draft`: from a request in plain words to a pack.
use crate::filter_cli::use_settings;
use crate::human_cli::read_file;
use anyhow::{anyhow, bail, Result};
use decflow_core::{CascadeConfig, CascadePack, FrontierProvider, FrontierRequest, Input, ProvenanceLedger};
use decflow_providers::MultiFrontierProvider;
use std::path::PathBuf;

/// Characters of each text sample that the model sees.
const SAMPLE_CHARS: usize = 8000;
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
- Use the labels the request names, word for word. Quote a label that is not a plain word. Unless they cover every case, add `other`.
- If the request names no labels, choose sensible ones yourself, from the typical items if there are any. That is never a reason to refuse.
- For an amount or a degree, use ranges as labels.
- If a part of the request has no fixed set of answers (writing, summing up, extracting free text, arithmetic, comparing items with each other), leave it out and say so in a `#` comment on the first line.
- If nothing is left, reply with one line: CANNOT: and the reason."#;

pub fn run(request: &str, samples: &[PathBuf], profile: Option<String>) -> Result<()> {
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
        match toml::from_str::<CascadePack>(pack).map_err(|e| e.to_string()).and_then(|p| p.validate()) {
            Ok(()) => {
                println!("{pack}");
                return Ok(());
            }
            Err(e) => mistake = e,
        }
        input.push_text(&format!("\n\nYou replied:\n{pack}\n\nThat has a mistake: {mistake}\nReply with the corrected TOML only."));
    }
    Err(anyhow!("the model wrote no valid pack: {mistake}"))
}
