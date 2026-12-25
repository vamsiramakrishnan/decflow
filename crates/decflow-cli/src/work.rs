//! Requests that need tools or agents: the router loop over whatever is connected.
use crate::config_cli::load_resolved;
use crate::filter_cli::Items;
use crate::human_cli::{frontier_request, load_inputs};
use crate::{load_hooks_file, FsNodeLoader};
use anyhow::{anyhow, bail, Result};
use decflow_core::{
    build_pack_from_registries, run_router_ctx, ConfigOverrides, EvidenceItem, FrontierProvider, HookChain, McpServerRef,
    NodeLoader, ProvenanceLedger, ResolvedConfig, RouterPack, RuntimeContext, SessionEvent, SessionRecorder, SessionStore, ToolKind,
    ToolSpec, ToolTransport,
};
use decflow_providers::{fetch, list_mcp_tools, CompositeExecutor, CompositeHookHandler, ConfigStore, JsonlSessionStore, MultiFrontierProvider};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;

const AGENTS: &str = "https://cdn.agentclientprotocol.com/registry/v1/latest/registry.json";
/// Times that an agent may try to satisfy `--check`.
const ATTEMPTS: usize = 3;
const MAX_STEPS: usize = 12;
/// Of each tool's description, what the decision model sees.
const MAX_DESCRIPTION: usize = 600;

#[derive(clap::Args)]
pub struct Limits {
    /// Let tools and agents change things. Without it they can only read.
    #[arg(long)]
    pub allow_mutating: bool,
    /// A shell command that must succeed before the work counts as done, for example "cargo test".
    #[arg(long)]
    pub check: Option<String>,
}

/// The tools of every registered MCP server, with their arguments. One that says nothing about itself may change things.
pub fn server_tools() -> Vec<ToolSpec> {
    let servers = ConfigStore::default_open().load_mcp().unwrap_or_default().servers;
    let ask = |s: &McpServerRef| list_mcp_tools(&s.cmd, s.url.as_deref(), &s.mode, s.auth_env.as_deref());
    let lists: Vec<_> = thread::scope(|scope| {
        let asked: Vec<_> = servers.iter().map(|s| scope.spawn(move || ask(s))).collect();
        asked.into_iter().map(|a| a.join()).collect()
    });
    let mut tools = Vec::new();
    for (server, list) in servers.iter().zip(lists) {
        let list = match list {
            Ok(Ok(list)) => list,
            Ok(Err(e)) => {
                eprintln!("decflow: {} did not answer: {e}", server.name);
                continue;
            }
            Err(_) => continue,
        };
        for t in list["tools"].as_array().into_iter().flatten() {
            let name = t["name"].as_str().unwrap_or_default().to_string();
            if !server.tools.is_empty() && !server.tools.contains(&name) {
                continue;
            }
            let reads = t["annotations"]["readOnlyHint"] == true || server.idempotent_tools.contains(&name);
            let about: String = t["description"].as_str().unwrap_or_default().chars().take(MAX_DESCRIPTION).collect();
            tools.push(ToolSpec {
                mutating: !reads,
                idempotent: reads,
                repeatable: true,
                cmd: server.cmd.clone(),
                url: server.url.clone(),
                mcp_mode: Some(server.mode.clone()),
                auth_env: server.auth_env.clone(),
                input_schema: Some(t["inputSchema"].clone()),
                mcp_tool: Some(name.clone()),
                ..ToolSpec::new(format!("{}_{name}", server.name), format!("{}: {about}", server.name), ToolKind::Tool, ToolTransport::Mcp, 1.0)
            });
        }
    }
    tools
}

/// The command that starts an agent, from the public list of agents that speak ACP.
pub fn find_agent(name: &str) -> Result<Vec<String>> {
    let id = match name {
        "agy" | "antigravity" => return Ok(vec!["agy".into(), "acp".into()]),
        "claude" => "claude-acp",
        "codex" => "codex-acp",
        other => other,
    };
    let (_, list) = fetch(AGENTS).map_err(|e| anyhow!("{AGENTS}: {e}"))?;
    let list: Value = serde_json::from_slice(&list)?;
    let agents = list["agents"].as_array().cloned().unwrap_or_default();
    let Some(agent) = agents.iter().find(|a| a["id"] == id) else {
        let known: Vec<&str> = agents.iter().filter_map(|a| a["id"].as_str()).collect();
        bail!("no agent '{name}'. Known: {}", known.join(", "));
    };
    let (npx, uvx) = (&agent["distribution"]["npx"], &agent["distribution"]["uvx"]);
    let (mut cmd, run) = match (npx["package"].as_str(), uvx["package"].as_str()) {
        (Some(package), _) => (vec!["npx".into(), "-y".into(), package.into()], npx),
        (_, Some(package)) => (vec!["uvx".into(), package.into()], uvx),
        _ => bail!("{name} is a program to install first: {}\nThen: decflow acp add --name {name} --cmd <program> --cmd acp", agent["repository"].as_str().or(agent["website"].as_str()).unwrap_or("")),
    };
    cmd.extend(run["args"].as_array().into_iter().flatten().filter_map(|a| a.as_str().map(String::from)));
    Ok(cmd)
}

/// A router pack over everything that is connected.
pub fn connected(settings: &ResolvedConfig) -> RouterPack {
    let agents = ConfigStore::default_open().load_agents().unwrap_or_default();
    let mut pack = build_pack_from_registries(settings, &Default::default(), &agents);
    pack.tools.extend(server_tools());
    pack
}

/// Says each step as it starts.
struct Spoken(JsonlSessionStore);

impl SessionStore for Spoken {
    fn append(&mut self, event: &SessionEvent) -> Result<(), String> {
        if event.kind == "tool_started" {
            let args = Some(&event.payload["args"]).filter(|a| a.as_object().is_some_and(|a| !a.is_empty()));
            eprintln!("decflow: {} {}", event.payload["tool"].as_str().unwrap_or(""), args.map_or(String::new(), Value::to_string));
        }
        let said = event.payload["evidence"].as_str().unwrap_or("");
        if event.kind == "tool_completed" && said.starts_with("FAILED: ") {
            eprintln!("decflow: {:.300}", said.lines().next().unwrap_or(""));
        }
        self.0.append(event)
    }

    fn load_all(&self) -> Result<Vec<SessionEvent>, String> {
        self.0.load_all()
    }
}

/// Work on the request until it is met. True if it was.
pub fn run(request: &str, items: &Items, limits: &Limits, packs: BTreeMap<String, String>, profile: Option<String>) -> Result<bool> {
    let flags = ConfigOverrides { active_profile: profile, allow_mutating: limits.allow_mutating.then_some(true), ..Default::default() };
    let (_, _, settings) = load_resolved(&flags)?;
    let mut pack = connected(&settings);
    if pack.tools.len() == 1 {
        bail!("this needs a tool or an agent, and none is connected. For example:\n  decflow acp add claude        # or agy, codex, gemini, any agent that speaks ACP\n  decflow mcp add --name linear --url https://mcp.linear.app/mcp --auth-env LINEAR_API_KEY");
    }
    let answer = format!("Do what the request asks, from the evidence below. Do not invent facts.\nREQUEST: {request}");
    for t in &mut pack.tools {
        match t.kind {
            ToolKind::FrontierLlm => {
                t.prompt = Some(answer.clone());
                t.description = "Write the final answer from the evidence that is there. It cannot look anything up or change anything.".into();
            }
            ToolKind::CodingAgent => {
                t.prompt = Some(request.to_string());
                t.timeout_s = t.timeout_s.max(Some(1800));
                t.idempotent = false;
            }
            _ => {}
        }
    }
    pack.tools.extend(packs.into_iter().map(|(path, asks)| ToolSpec {
        node_pack: Some(path.clone()),
        ..ToolSpec::new(path, format!("Answers these questions about the evidence: {asks}"), ToolKind::SelfRecurse, ToolTransport::Subprocess, 1.0)
    }));
    pack.max_steps = MAX_STEPS;
    pack.continue_on_error = true;
    pack.goal = request.to_string();

    let mut ledger = ProvenanceLedger::new();
    ledger.add_evidence(EvidenceItem::new("request", request));
    let files: Vec<String> = items.files.iter().map(|f| f.display().to_string()).collect();
    if !files.is_empty() || !io::stdin().is_terminal() {
        for item in load_inputs(&files).map(|(_, items)| items).unwrap_or_default() {
            ledger.add_evidence(item);
        }
    }
    let model = MultiFrontierProvider::from_env();
    let hook_file = settings.hooks_file.value.as_ref().map(PathBuf::from);
    let hooks = HookChain::new(hook_file.as_deref().map(load_hooks_file).transpose()?.unwrap_or_default());
    let handler = CompositeHookHandler::new().with_base_dir(Path::new(".")).with_multi_provider(Arc::new(model.clone()));
    let tools = CompositeExecutor::new();
    let loader: &dyn NodeLoader = &FsNodeLoader { base_dir: PathBuf::from(".") };
    let id = JsonlSessionStore::new_session_id();
    let mut log = Spoken(JsonlSessionStore::open(&id).map_err(|e| anyhow!(e))?);
    let mut cost = 0.0;
    let mut passed = limits.check.is_none();
    for _ in 0..if passed { 1 } else { ATTEMPTS } {
        let mut recorder = SessionRecorder::new(&id, &mut log).map_err(|e| anyhow!(e))?;
        let mut ctx = RuntimeContext {
            decision: &model,
            frontier: &model,
            executor: &tools,
            hooks: &hooks,
            hook_handler: &handler,
            node_loader: loader,
            recorder: Some(&mut recorder),
            session_id: id.clone(),
            depth: 0,
            active_packs: BTreeSet::from([pack.name.clone()]),
        };
        let done = run_router_ctx(&pack, "request", &mut ledger, &[], &mut ctx)?;
        cost += done.telemetry.est_usd;
        let refused = done.resolved.get("acp_permissions").and_then(Value::as_array).is_some_and(|p| p.iter().any(|p| p["allowed"] == false));
        if refused {
            eprintln!("decflow: the agent wanted to change something and was refused. To allow it, add --allow-mutating");
        }
        let last = done.tool_path.last().and_then(|id| pack.tools.iter().find(|t| &t.id == id));
        let answered = last.is_some_and(|t| matches!(t.kind, ToolKind::CodingAgent | ToolKind::FrontierLlm));
        let stuck = !done.escalated.is_empty();
        if stuck {
            let why: Vec<&str> = done.escalated.iter().map(String::as_str).filter(|e| *e != pack.name).collect();
            let hidden: Vec<&str> = pack.tools.iter().filter(|t| t.mutating && !pack.allow_mutating).map(|t| t.id.as_str()).collect();
            eprintln!("decflow: could not finish with what is connected. {}", why.join(", "));
            if !hidden.is_empty() {
                eprintln!("decflow: these need --allow-mutating: {}", hidden.join(", "));
            }
        }
        if answered {
            // An agent may end without a word. Then the last evidence is not its answer.
            println!("{}", ledger.evidence().last().filter(|e| e.source != "request").map_or("", |e| e.text.trim()));
        } else if !stuck {
            let mut prompt = decflow_core::Input::from(answer.clone() + "\n\n");
            prompt.append(ledger.render_input());
            println!("{}", model.generate(&frontier_request(&settings, prompt))?.text.trim());
        }
        let Some(check) = &limits.check else {
            passed = !stuck && !refused;
            break;
        };
        let out = Command::new("/bin/bash").args(["-c", check]).stdin(std::process::Stdio::null()).output()?;
        passed = out.status.success();
        eprintln!("decflow: `{check}` {}", if passed { "passed" } else { "failed" });
        if passed {
            break;
        }
        let said = [out.stdout, out.stderr].concat();
        let end = String::from_utf8_lossy(&said[said.len().saturating_sub(6000)..]).into_owned();
        ledger.add_evidence(EvidenceItem::new(format!("check: {check}"), end));
        pack.goal = format!("{request}\nThe work so far is not enough: `{check}` fails. Its output is in the evidence. Fix the cause.");
        for t in pack.tools.iter_mut().filter(|t| t.kind == ToolKind::CodingAgent) {
            t.prompt = Some(pack.goal.clone());
        }
    }
    eprintln!("decflow: about ${cost:.4} without the agents' own cost, log: decflow sessions show {id}");
    Ok(passed)
}
