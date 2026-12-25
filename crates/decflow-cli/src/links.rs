//! From a link to what is behind it: a known rule, a connected MCP server, or the open web, in that order.
use crate::config_cli::load_resolved;
use crate::filter_cli::pick_one;
use crate::work::server_tools;
use anyhow::{anyhow, bail, Context, Result};
use decflow_core::{fill_args, EvidenceItem, FrontierRequest, Input, Media, ProvenanceLedger, ToolExecutor, ToolSpec};
use decflow_providers::{fetch, run_command_with_timeout, CompositeExecutor, MultiFrontierProvider};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

/// Rules that need no set-up beyond the `gh` command. Yours, in `~/.decflow/links.toml`, come first.
const BUILT_IN: &str = r##"
[[links]]
match = "https://github.com/{owner}/{repo}/issues/{number}"
run = [
  ["gh", "api", "repos/{owner}/{repo}/issues/{number}", "--jq", "\"# \" + .title + \"\\nby \" + .user.login + \", \" + .state + \"\\n\\n\" + (.body // \"\")"],
  ["gh", "api", "repos/{owner}/{repo}/issues/{number}/comments", "--jq", ".[] | \"\\n## \" + .user.login + \"\\n\" + .body"],
]

[[links]]
match = "https://github.com/{owner}/{repo}/pull/{number}"
run = [
  ["gh", "api", "repos/{owner}/{repo}/pulls/{number}", "--jq", "\"# \" + .title + \"\\nby \" + .user.login + \", \" + .state + \"\\n\\n\" + (.body // \"\")"],
  ["gh", "api", "repos/{owner}/{repo}/issues/{number}/comments", "--jq", ".[] | \"\\n## \" + .user.login + \"\\n\" + .body"],
  ["gh", "api", "repos/{owner}/{repo}/pulls/{number}", "-H", "Accept: application/vnd.github.diff"],
]
"##;
const READER: &str = "Somebody wants to read what is behind this link. Which tool returns the content of exactly that page or item?";

#[derive(Default, Serialize, Deserialize)]
struct Rules {
    #[serde(default)]
    links: Vec<Rule>,
}

/// `{name}` stands for one part of the link, up to the next `/`, `?`, `#` or `&`. `{url}` is the whole link.
#[derive(Serialize, Deserialize)]
struct Rule {
    r#match: String,
    /// Commands whose output, joined, is the content. No shell is involved.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    run: Vec<Vec<String>>,
    /// Or a tool of a connected MCP server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool: Option<String>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    args: Map<String, Value>,
}

pub fn is_link(text: &str) -> bool {
    (text.starts_with("https://") || text.starts_with("http://")) && !text.contains(char::is_whitespace)
}

/// The links in a request, without the punctuation around them.
pub fn in_text(text: &str) -> Vec<PathBuf> {
    let words = text.split_whitespace().map(|w| w.trim_matches(|c| "<>()[]\"',.;:!?".contains(c)));
    words.filter(|w| is_link(w)).map(PathBuf::from).collect()
}

pub fn read(url: &str) -> Result<EvidenceItem> {
    let content = |text| EvidenceItem::new_untrusted(url, text);
    let path = load_resolved(&Default::default())?.0.root().join("links.toml");
    let mut mine: Rules = match fs::read_to_string(&path) {
        Ok(raw) => toml::from_str(&raw).with_context(|| path.display().to_string())?,
        Err(_) => Rules::default(),
    };
    let mut tried = Vec::new();
    for rule in mine.links.iter().chain(&toml::from_str::<Rules>(BUILT_IN)?.links) {
        let Some(parts) = parts(&rule.r#match, url) else { continue };
        match rule.read(&parts) {
            Ok(text) => return Ok(content(text)),
            Err(e) => tried.push(format!("{e:#}")),
        }
    }
    match ask_servers(url) {
        Ok(Some((rule, text))) => {
            if let Some(rule) = rule {
                eprintln!("decflow: from now on, {} is read with {}   (kept in {})", rule.r#match, rule.tool.as_deref().unwrap_or(""), path.display());
                mine.links.push(rule);
                fs::create_dir_all(path.parent().unwrap_or(&path))?;
                fs::write(&path, toml::to_string(&mine)?)?;
            }
            return Ok(content(text));
        }
        Ok(None) => {}
        Err(e) => tried.push(format!("{e:#}")),
    }
    match fetch(url) {
        Ok((mime, bytes)) if ["image/", "audio/", "video/", "application/pdf"].iter().any(|m| mime.starts_with(m)) => {
            Ok(content("(file)".into()).with_images(vec![Media::from_bytes(&mime, &bytes)]))
        }
        Ok((mime, bytes)) => {
            let text = String::from_utf8_lossy(&bytes);
            let text = if mime.contains("html") { without_tags(&text) } else { text.into_owned() };
            Ok(content(text))
        }
        Err(e) => {
            tried.push(e);
            bail!("could not read {url}: {}\nConnect what can read it with `decflow mcp add`, or name a command in {}", tried.join("; "), path.display())
        }
    }
}

/// The parts of `url` that stand where `pattern` has `{names}`. The link may go on after the pattern ends.
fn parts(pattern: &str, url: &str) -> Option<BTreeMap<String, String>> {
    let mut found = BTreeMap::from([("url".to_string(), url.to_string())]);
    let mut rest = url;
    let mut pieces = pattern.split('{');
    rest = rest.strip_prefix(pieces.next()?)?;
    for piece in pieces {
        let (name, literal) = piece.split_once('}')?;
        let end = rest.find(['/', '?', '#', '&']).unwrap_or(rest.len());
        let value = &rest[..end];
        // A command must never take a part of a link for an option.
        if value.is_empty() || value.starts_with('-') {
            return None;
        }
        found.insert(name.to_string(), value.to_string());
        rest = rest[end..].strip_prefix(literal)?;
    }
    (rest.is_empty() || pattern.ends_with('/') || rest.starts_with(['/', '?', '#', '&'])).then_some(found)
}

fn filled(template: &str, parts: &BTreeMap<String, String>) -> String {
    parts.iter().fold(template.to_string(), |t, (name, value)| t.replace(&format!("{{{name}}}"), value))
}

impl Rule {
    fn read(&self, parts: &BTreeMap<String, String>) -> Result<String> {
        if let Some(tool) = &self.tool {
            let tools = tools();
            let tool = tools.iter().find(|t| &t.id == tool).with_context(|| format!("no connected server has {tool}"))?;
            let args = self.args.iter().map(|(name, value)| {
                let Some(text) = value.as_str().map(|v| filled(v, parts)) else { return (name.clone(), value.clone()) };
                let wants = tool.input_schema.as_ref().map(|s| &s["properties"][name]["type"]);
                let number = text.parse::<i64>().ok().filter(|_| wants.is_some_and(|w| w == "integer" || w == "number"));
                (name.clone(), number.map_or(Value::String(text), Value::from))
            });
            return call(tool, args.collect());
        }
        let mut text = String::new();
        for line in &self.run {
            let (program, args) = line.split_first().context("an empty command")?;
            let mut command = Command::new(program);
            command.args(args.iter().map(|a| filled(a, parts)));
            let out = run_command_with_timeout(command, &[], Duration::from_secs(60), program)?;
            if !out.status.success() {
                bail!("{program}: {}", out.stderr_snippet.trim());
            }
            text += &String::from_utf8_lossy(&out.stdout);
        }
        Ok(text)
    }
}

/// What the connected servers offer for reading, asked for once.
fn tools() -> &'static [ToolSpec] {
    static TOOLS: OnceLock<Vec<ToolSpec>> = OnceLock::new();
    TOOLS.get_or_init(|| server_tools().into_iter().filter(|t| !t.mutating).collect())
}

fn call(tool: &ToolSpec, args: BTreeMap<String, Value>) -> Result<String> {
    static SERVERS: OnceLock<CompositeExecutor> = OnceLock::new();
    let envelope = ProvenanceLedger::new().delegate_envelope("link", "readonly", &BTreeMap::new()).with_args(args);
    let out = SERVERS.get_or_init(CompositeExecutor::new).execute(tool, &envelope)?;
    out.evidence.filter(|t| !t.trim().is_empty()).context("the tool returned nothing")
}

/// Let the decision model choose a tool that can read the link. What worked becomes a rule for links like it.
fn ask_servers(url: &str) -> Result<Option<(Option<Rule>, String)>> {
    if tools().is_empty() {
        return Ok(None);
    }
    let mut options: BTreeMap<String, String> = tools().iter().map(|t| (t.id.clone(), t.description.clone())).collect();
    options.insert("none".into(), "No tool belongs to the site of this link. It is an ordinary web page.".into());
    let chosen = pick_one(READER.into(), options, url, None)?;
    let Some(tool) = tools().iter().find(|t| t.id == chosen) else { return Ok(None) };
    let schema = tool.input_schema.clone().unwrap_or_default();
    let (_, _, settings) = load_resolved(&Default::default())?;
    let request = FrontierRequest {
        model: settings.frontier_model.value,
        input: Input::from(format!("GOAL: read what is behind this link: {url}")),
        thinking_level: Some("low".into()),
        provider: Some(settings.frontier_provider.value).filter(|p| p != "gemini"),
        base_url: settings.frontier_url.value,
        auth_env: settings.frontier_auth_env.value,
    };
    let (args, _) = fill_args(&tool.description, &schema, request, &MultiFrontierProvider::from_env())?;
    let args = args.map_err(|e| anyhow!("{} needs {e}", tool.id))?;
    // Only what the link says, or the schema allows, goes to the server.
    let made_up = args.iter().find(|(name, value)| match value {
        Value::Bool(_) => false,
        Value::String(s) => !url.contains(s.as_str()) && schema["properties"][name.as_str()]["enum"].is_null(),
        other => !url.contains(&other.to_string()),
    });
    if let Some((name, value)) = made_up {
        bail!("{}: {name} = {value} does not stand in the link", tool.id);
    }
    let text = call(tool, args.clone())?;
    Ok(Some((learn(url, tool, args), text)))
}

/// Put `{name}` where each argument stands in the link. No rule if it is not clear where that is.
fn learn(url: &str, tool: &ToolSpec, args: BTreeMap<String, Value>) -> Option<Rule> {
    let mut parts: Vec<String> = url.split('/').map(String::from).collect();
    let (mut last, mut rule_args) = (0, Map::new());
    for (name, value) in args {
        let text = value.as_str().map_or(value.to_string(), String::from);
        let at: Vec<usize> = (3..parts.len()).filter(|&i| parts[i] == text).collect();
        let template = match at[..] {
            _ if text == url => "{url}".to_string(),
            [i] => {
                parts[i] = format!("{{{name}}}");
                last = last.max(i);
                parts[i].clone()
            }
            _ if value.is_boolean() || !url.contains(&text) => {
                rule_args.insert(name, value);
                continue;
            }
            _ => return None,
        };
        rule_args.insert(name, template.into());
    }
    // With the whole link as argument, one tool reads the whole site.
    let pattern = if last == 0 { parts[..3].join("/") + "/" } else { parts[..=last].join("/") };
    Some(Rule { r#match: pattern, run: vec![], tool: Some(tool.id.clone()), args: rule_args })
}

/// The words of a web page.
fn without_tags(html: &str) -> String {
    let mut text = String::new();
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        text += &rest[..start];
        let tag = rest[start + 1..].get(..6).unwrap_or("").to_ascii_lowercase();
        let end = if tag == "script" { "</script>" } else if tag.starts_with("style") { "</style>" } else if tag.starts_with("!--") { "-->" } else { ">" };
        text.push(if tag.starts_with(['a', 'b', 's', 'i', 'e', '/']) { ' ' } else { '\n' });
        rest = rest[start..].find(end).map_or("", |i| &rest[start + i + end.len()..]);
    }
    text += rest;
    for (code, sign) in [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&nbsp;", " "), ("&amp;", "&")] {
        text = text.replace(code, sign);
    }
    let lines = text.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "));
    lines.filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::{ToolKind, ToolTransport};
    use serde_json::json;

    #[test]
    fn a_rule_learned_from_one_link_reads_the_next() {
        let tool = ToolSpec::new("tracker_get".into(), String::new(), ToolKind::Tool, ToolTransport::Mcp, 1.0);
        let args = |v: Value| serde_json::from_value(v).unwrap();
        let url = "https://tracker.example/acme/issue/ENG-12/login-broken";
        let rule = learn(url, &tool, args(json!({"id": "ENG-12", "full": true}))).unwrap();
        assert_eq!(rule.r#match, "https://tracker.example/acme/issue/{id}");
        let next = parts(&rule.r#match, "https://tracker.example/acme/issue/ENG-99?tab=1").unwrap();
        assert_eq!(filled(rule.args["id"].as_str().unwrap(), &next), "ENG-99");
        assert!(parts(&rule.r#match, "https://tracker.example/acme/issue/--delete").is_none());
        assert!(parts(&rule.r#match, "https://tracker.example.evil/acme/issue/ENG-1").is_none());
        // Which `acme` is the owner? One example does not say.
        assert!(learn("https://x.example/acme/acme/7", &tool, args(json!({"owner": "acme", "repo": "acme"}))).is_none());
    }

    #[test]
    fn a_page_is_reduced_to_its_words() {
        assert_eq!(without_tags("<p>One &amp; <b>two</b></p><script>if (a<b) x()</script><p>three</p>"), "One & two\nthree");
    }
}
