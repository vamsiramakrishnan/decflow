//! `decflow teach`: keep corrections beside a pack, and improve the pack from them.
use crate::human_cli::read_file;
use crate::links::is_link;
use crate::refine_cli::{exec_refine, RefineArgs};
use anyhow::{anyhow, bail, Context, Result};
use decflow_core::{sha256_hex, NodeRef};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub fn run(pack: PathBuf, item: Option<String>, answers: Vec<String>) -> Result<()> {
    let lessons = pack.with_extension("examples.jsonl");
    match item {
        Some(item) => remember(&pack, &lessons, item, &answers),
        None => improve(pack, lessons),
    }
}

fn remember(pack: &Path, lessons: &Path, item: String, answers: &[String]) -> Result<()> {
    let NodeRef::Cascade(checks) = crate::load_pack(pack)? else { bail!("teach works with cascade packs") };
    let mut gold = Map::new();
    for answer in answers {
        let (key, label) = answer.split_once('=').with_context(|| format!("'{answer}' is not key=label"))?;
        let check = checks.checks.iter().find(|c| c.key() == key).with_context(|| {
            format!("no question '{key}'. There are: {}", checks.checks.iter().map(|c| c.key()).collect::<Vec<_>>().join(", "))
        })?;
        if !check.allowed_labels().contains(&label) {
            bail!("{key} is one of: {}", check.allowed_labels().join(", "));
        }
        gold.insert(key.into(), json!(label));
    }
    if gold.is_empty() {
        bail!("say what is right, for example: {}=...", checks.checks.first().map_or("key", |c| c.key()));
    }
    let text = if is_link(&item) || Path::new(&item).is_file() {
        let read = read_file(Path::new(&item))?;
        if !read.images.is_empty() {
            bail!("teach takes text for now, not pictures or PDFs");
        }
        read.text
    } else {
        item
    };
    let id = &sha256_hex(text.trim().as_bytes())[..12];
    let known = if lessons.exists() { fs::read_to_string(lessons)? } else { String::new() };
    let mut rows: Vec<Value> = known.lines().map(serde_json::from_str).collect::<Result<_, _>>().with_context(|| lessons.display().to_string())?;
    // A second lesson about the same text adds to the first, or corrects it.
    match rows.iter_mut().find(|r| r["id"] == id).and_then(|r| r["gold"].as_object_mut()) {
        Some(old) => old.extend(gold),
        None => rows.push(json!({"id": id, "input": text.trim(), "gold": gold})),
    }
    let count = rows.len();
    fs::write(lessons, rows.iter().map(|r| format!("{r}\n")).collect::<String>())?;
    eprintln!("decflow: {count} examples in {}. To improve the pack from them: decflow teach {}", lessons.display(), pack.display());
    Ok(())
}

fn improve(pack: PathBuf, lessons: PathBuf) -> Result<()> {
    if !lessons.exists() {
        bail!("no examples yet. Give one: decflow teach {} ITEM key=label", pack.display());
    }
    let better = pack.with_extension("better");
    let report = exec_refine(RefineArgs {
        pack: pack.clone(),
        dataset: lessons,
        out: better.clone(),
        checks: Vec::new(),
        max_checks: 3,
        candidates: 3,
        model: None,
        thinking: "high".into(),
        vcr: "off".into(),
        vcr_dir: None,
        jobs: 16,
        progress: false,
    })?;
    for r in report["checks"].as_array().into_iter().flatten() {
        eprintln!("decflow: {}: {}", r["check"].as_str().unwrap_or(""), r["outcome"].as_str().unwrap_or(""));
    }
    if report["changed"].as_array().is_none_or(Vec::is_empty) {
        fs::remove_file(better)?;
        eprintln!("decflow: {} stays as it is", pack.display());
        return Ok(());
    }
    let before = pack.with_extension("before");
    fs::rename(&pack, &before).map_err(|e| anyhow!("{}: {e}", before.display()))?;
    fs::rename(better, &pack)?;
    eprintln!("decflow: improved {}. The old one is {}", pack.display(), before.display());
    Ok(())
}
