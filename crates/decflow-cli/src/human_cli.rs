use crate::config_cli::{
    format_status_line, interactive_a2a, interactive_acp, interactive_config, interactive_effort,
    interactive_hooks, interactive_mcp, interactive_model, interactive_profile, load_resolved,
};
use crate::inline_ui::{print_status_banner, read_prompt_line};
use anyhow::{anyhow, Context, Result};
use decflow_core::{
    build_pack_from_registries, parse_pack, run_router_ctx, ConfigOverrides, EvidenceItem,
    FrontierProvider, FrontierRequest, HookChain, HookContext, HookPolicyPack, HookSpec,
    HookVerdict, Image, Input, NodeLoader, ProvenanceLedger, RouterPack, RuntimeContext, SessionRecorder,
};
use decflow_providers::{
    CompositeExecutor, CompositeHookHandler, HostRpcCallback, JsonlSessionStore,
    MultiFrontierProvider, VcrMode, VcrProvider,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAX_DIR_FILES: usize = 32;
const MAX_FILE_BYTES: u64 = 256 * 1024;
const SLASH_COMMANDS: &[&str] = &[
    "/config", "/model", "/effort", "/mcp", "/a2a", "/acp", "/hooks", "/profile", "/doctor",
    "/file", "/attest", "/status", "/trace", "/help", "/quit",
];

/// Load one or more inputs: file paths, directories (recursive, skips .git/target/node_modules),
/// `-` for stdin, inline text, OR auto-read piped stdin when no inputs are provided.
pub fn load_inputs(targets: &[String]) -> Result<(String, Vec<EvidenceItem>)> {
    if targets.is_empty() {
        if !io::stdin().is_terminal() {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).context("reading piped stdin")?;
            if !buf.trim().is_empty() {
                return Ok(("stdin".into(), vec![EvidenceItem::new("stdin", buf)]));
            }
        }
        return Err(anyhow!(
            "no input provided — pass --input <path|dir|-|text> or pipe text on stdin"
        ));
    }

    let mut items = Vec::new();
    let mut primary_id = "input".to_string();

    for (idx, target) in targets.iter().enumerate() {
        if target == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).context("reading stdin")?;
            if idx == 0 {
                primary_id = "stdin".into();
            }
            items.push(EvidenceItem::new("stdin", buf));
            continue;
        }
        let is_path = !target.contains('\n') && !target.contains('\0') && target.len() <= 4096 && {
            Path::new(target).exists()
        };
        if is_path {
            let p = Path::new(target);
            if p.is_file() {
                let mime = p.extension().and_then(|e| e.to_str()).and_then(Image::mime_for_extension);
                let (text, images) = match mime {
                    Some(mime) => {
                        let bytes = fs::read(p).with_context(|| format!("reading file {}", p.display()))?;
                        ("(picture)".to_string(), vec![Image::from_bytes(mime, &bytes)])
                    }
                    None => {
                        let text = fs::read_to_string(p)
                            .with_context(|| format!("reading file {}", p.display()))?;
                        (text, Vec::new())
                    }
                };
                if idx == 0 {
                    primary_id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("file").to_string();
                }
                let src = format!(
                    "file:{}",
                    p.file_name().and_then(|s| s.to_str()).unwrap_or(target)
                );
                items.push(EvidenceItem::new(src, text).with_images(images));
            } else if p.is_dir() {
                if idx == 0 {
                    primary_id = p.file_name().and_then(|s| s.to_str()).unwrap_or("dir").to_string();
                }
                collect_dir_evidence(p, p, &mut items)?;
            }
        } else {
            if idx == 0 {
                primary_id = "inline".into();
            }
            items.push(EvidenceItem::new(format!("inline:{idx}"), target.clone()));
        }
    }
    Ok((primary_id, items))
}

fn collect_dir_evidence(root: &Path, dir: &Path, out: &mut Vec<EvidenceItem>) -> Result<()> {
    let Ok(rd) = fs::read_dir(dir) else { return Ok(()) };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if out.len() >= MAX_DIR_FILES {
            return Ok(());
        }
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if matches!(name, ".git" | "target" | "node_modules" | ".venv" | "__pycache__") {
            continue;
        }
        if path.is_dir() {
            collect_dir_evidence(root, &path, out)?;
        } else if path.is_file() {
            let meta = fs::metadata(&path).ok();
            if meta.map(|m| m.len() > MAX_FILE_BYTES).unwrap_or(true) {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&path) {
                let rel = path.strip_prefix(root).unwrap_or(&path).display().to_string();
                out.push(EvidenceItem::new(format!("file:{rel}"), text));
            }
        }
    }
    Ok(())
}

/// Parse `key=value` Lane-2 authoritative human attestations.
pub fn parse_attestations(pairs: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for pair in pairs {
        let Some((k, v)) = pair.split_once('=') else {
            return Err(anyhow!("invalid --attest '{pair}' (expected key=value)"));
        };
        map.insert(k.trim().to_string(), v.trim().to_string());
    }
    Ok(map)
}

/// Direct zero-pack prompt command (`decflow ask`) supporting ANY configured LLM backend
/// (Gemini, OpenAI/OpenRouter/vLLM/Ollama, Anthropic Claude) with clean human output.
#[allow(clippy::too_many_arguments)]
pub fn exec_ask(
    prompt: &str,
    inputs: &[String],
    model: &str,
    provider_opt: Option<String>,
    base_url: Option<String>,
    auth_env: Option<String>,
    thinking_level: Option<String>,
    vcr_mode: VcrMode,
    vcr_dir: PathBuf,
    as_json: bool,
) -> Result<()> {
    let mut full_input = Input::from(prompt);
    if !inputs.is_empty() || !io::stdin().is_terminal() {
        if let Ok((_, items)) = load_inputs(inputs) {
            let mut ledger = ProvenanceLedger::new();
            for item in items {
                ledger.add_evidence(item);
            }
            full_input.push_text("\n\n");
            full_input.append(ledger.render_input());
        }
    }
    let inner = MultiFrontierProvider::from_env().with_defaults(provider_opt.clone(), base_url.clone(), auth_env.clone());
    let prov = VcrProvider::new(inner, vcr_dir, vcr_mode);
    let resp = prov
        .generate(&FrontierRequest {
            model: model.to_string(),
            input: full_input,
            thinking_level,
            provider: provider_opt,
            base_url,
            auth_env,
        })
        .map_err(|e| anyhow!(e))?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "model": resp.model,
                "text": resp.text,
                "usage": resp.usage,
            }))?
        );
    } else {
        println!("{}", resp.text);
        eprintln!(
            "\n[decflow] model={} in={} out={} thought={} cached={}",
            resp.model,
            resp.usage.total_input_tokens,
            resp.usage.total_output_tokens,
            resp.usage.total_thought_tokens,
            resp.usage.total_cached_tokens
        );
    }
    Ok(())
}

/// Interactive `fx`-style shell-first harness REPL (`decflow` on TTY or `decflow chat`):
/// - Inline arrow-key pickers & line editor with history + Tab completion (no alt-screen!)
/// - Live layered config reloading after `/config`, `/model`, `/effort`, `/mcp`, `/a2a`, `/acp`, `/hooks`, `/profile`
/// - Synthesizes a live `RouterPack` automatically from registered MCP/A2A/ACP tools when no `--pack` is given
/// - Interactive TTY approval prompts for `host_rpc` hooks.
#[allow(clippy::too_many_arguments)]
pub fn exec_chat(
    pack_path: Option<&Path>,
    hooks_path: Option<&Path>,
    flags: ConfigOverrides,
    session_opt: Option<String>,
    node_loader: &dyn NodeLoader,
) -> Result<()> {
    let sid = session_opt.unwrap_or_else(JsonlSessionStore::new_session_id);
    let mut store = JsonlSessionStore::open(&sid).map_err(|e| anyhow!(e))?;
    let mut rec = SessionRecorder::new(&sid, &mut store).map_err(|e| anyhow!(e))?;
    let mut ledger = ProvenanceLedger::new();
    let mut last_trace_len = 0usize;
    let mut history: Vec<String> = Vec::new();

    let (cfg_store, _, initial_res) = load_resolved(&flags)?;
    let explicit_pack: Option<RouterPack> = if let Some(pp) = pack_path {
        let raw = fs::read_to_string(pp).with_context(|| format!("reading pack {}", pp.display()))?;
        let ext = pp.extension().and_then(|e| e.to_str()).unwrap_or("toml");
        Some(parse_pack(&raw, ext).map_err(|e| anyhow!(e))?)
    } else {
        None
    };

    // Interactive TTY callback for `host_rpc` hooks inside the shell.
    let tty_cb: HostRpcCallback = Arc::new(|hook: &HookSpec, ctx: &HookContext| {
        eprint!(
            "\n[decflow hook:{}] {:?} tool={:?} payload={}\n  Approve? [a]llow / [d]eny / [e]scalate > ",
            hook.id, ctx.event, ctx.tool_id, ctx.payload
        );
        let _ = io::stderr().flush();
        let mut ans = String::new();
        let _ = io::stdin().read_line(&mut ans);
        let ch = ans.trim().to_ascii_lowercase();
        match ch.as_str() {
            "a" | "allow" | "y" | "yes" => Ok(HookVerdict::allow(&hook.id)),
            "e" | "escalate" => Ok(HookVerdict::escalate(&hook.id, "human escalated in chat")),
            _ => Ok(HookVerdict::deny(&hook.id, "human denied in chat")),
        }
    });

    println!("decflow v{} — session={sid}", env!("CARGO_PKG_VERSION"));
    print_status_banner(&format_status_line(&initial_res, &cfg_store));
    for w in &initial_res.warnings {
        println!("warning: {w}");
    }
    println!("Type a prompt, or `/config` `/model` `/mcp` `/a2a` `/acp` `/hooks` `/help` (Tab completes).\n");

    let mut turn = 0usize;
    loop {
        let Some(raw_line) = read_prompt_line("you> ", &history, SLASH_COMMANDS)? else {
            break;
        };
        let msg = raw_line.trim();
        if msg.is_empty() {
            continue;
        }
        history.push(msg.to_string());

        if msg == "/quit" || msg == "/exit" {
            break;
        }
        if msg == "/help" {
            println!("  /config               Interactive settings menu (provider, model, hooks, trust)");
            println!("  /model                Pick frontier provider/model/URL & check env key status");
            println!("  /effort               Set reasoning effort (thinking_level)");
            println!("  /mcp [list|add|rm]    Manage & probe MCP servers (stdio / Streamable HTTP SSE)");
            println!("  /a2a [list|add|rm]    Manage & probe A2A / Google ADK peers");
            println!("  /acp [list|add|rm]    Manage target ACP coding harnesses (fx acp, gemini --acp, ...)");
            println!("  /hooks [show|set|test] Manage hooks & run shadow replay on a saved session");
            println!("  /profile [list|use|save] Manage named profiles under ~/.decflow/profiles/");
            println!("  /doctor               Quick health check (keys, config, registries)");
            println!("  /file <path|dir>      Attach file(s) into Lane 1 immutable evidence");
            println!("  /attest k=v           Commit authoritative Lane 2 human attestation");
            println!("  /status               Show status bar, evidence count, and attestations");
            println!("  /trace                Print new Lane 3 trace entries from last turn");
            println!("  /quit                 Exit shell");
            continue;
        }
        if msg == "/config" {
            if let Err(e) = interactive_config(&cfg_store) { println!("[config error: {e}]"); }
            if let Ok((_, _, r)) = load_resolved(&flags) { print_status_banner(&format_status_line(&r, &cfg_store)); }
            continue;
        }
        if msg == "/model" {
            if let Err(e) = interactive_model(&cfg_store) { println!("[model error: {e}]"); }
            if let Ok((_, _, r)) = load_resolved(&flags) { print_status_banner(&format_status_line(&r, &cfg_store)); }
            continue;
        }
        if msg == "/effort" {
            if let Err(e) = interactive_effort(&cfg_store) { println!("[effort error: {e}]"); }
            if let Ok((_, _, r)) = load_resolved(&flags) { print_status_banner(&format_status_line(&r, &cfg_store)); }
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/mcp") {
            if rest.is_empty() || rest.starts_with(' ') {
                if let Err(e) = interactive_mcp(&cfg_store, rest) { println!("[mcp error: {e}]"); }
                continue;
            }
        }
        if let Some(rest) = msg.strip_prefix("/a2a") {
            if rest.is_empty() || rest.starts_with(' ') {
                if let Err(e) = interactive_a2a(&cfg_store, rest) { println!("[a2a error: {e}]"); }
                continue;
            }
        }
        if let Some(rest) = msg.strip_prefix("/acp") {
            if rest.is_empty() || rest.starts_with(' ') {
                if let Err(e) = interactive_acp(&cfg_store, rest) { println!("[acp error: {e}]"); }
                continue;
            }
        }
        if let Some(rest) = msg.strip_prefix("/hooks") {
            if rest.is_empty() || rest.starts_with(' ') {
                if let Err(e) = interactive_hooks(&cfg_store, rest) { println!("[hooks error: {e}]"); }
                continue;
            }
        }
        if let Some(rest) = msg.strip_prefix("/profile") {
            if rest.is_empty() || rest.starts_with(' ') {
                if let Err(e) = interactive_profile(&cfg_store, rest) { println!("[profile error: {e}]"); }
                continue;
            }
        }
        if msg == "/doctor" {
            let (_, _, r) = load_resolved(&flags)?;
            println!(
                "  GEMINI_API_KEY={}  OPENAI_API_KEY={}  ANTHROPIC_API_KEY={}",
                env_set("GEMINI_API_KEY", Some("GOOGLE_API_KEY")),
                env_set("OPENAI_API_KEY", None),
                env_set("ANTHROPIC_API_KEY", None),
            );
            println!("  config_home={}  trusted={}", cfg_store.root().display(), r.workspace_trusted);
            for w in &r.warnings { println!("  warning: {w}"); }
            continue;
        }
        if msg == "/status" {
            let (_, _, r) = load_resolved(&flags)?;
            print_status_banner(&format_status_line(&r, &cfg_store));
            println!(
                "session={sid} lane1_items={} lane2_attestations={:?}",
                ledger.evidence().len(),
                ledger.attestations()
            );
            continue;
        }
        if msg == "/trace" {
            for ev in &ledger.trace()[last_trace_len..] {
                println!("  {}", serde_json::to_string(ev)?);
            }
            last_trace_len = ledger.trace().len();
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/file ") {
            match load_inputs(&[rest.trim().to_string()]) {
                Ok((_, items)) => {
                    let n = items.len();
                    for it in items {
                        ledger.add_evidence(it);
                    }
                    println!("[attached {n} item(s) to Lane 1]");
                }
                Err(e) => println!("[attach error: {e}]"),
            }
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/attest ") {
            match parse_attestations(&[rest.trim().to_string()]) {
                Ok(m) => {
                    for (k, v) in m {
                        ledger.commit_attestation(k.clone(), v.clone());
                        println!("[Lane 2 committed: {k}={v}]");
                    }
                }
                Err(e) => println!("[attest error: {e}]"),
            }
            continue;
        }

        // Reload resolved config live so `/model`, `/hooks`, `/mcp`, `/a2a`, `/acp` take effect immediately!
        let (_, _, resolved) = load_resolved(&flags)?;
        let multi = MultiFrontierProvider::from_env().with_defaults(
            Some(resolved.frontier_provider.value.clone()),
            resolved.frontier_url.value.clone(),
            resolved.frontier_auth_env.value.clone(),
        );
        let mcp_reg = cfg_store.load_mcp().unwrap_or_default();
        let ag_reg = cfg_store.load_agents().unwrap_or_default();
        let has_registered_tools = !mcp_reg.servers.is_empty()
            || !ag_reg.a2a_peers.is_empty()
            || !ag_reg.acp_harnesses.is_empty();

        let mut active_pack: Option<RouterPack> = if let Some(mut p) = explicit_pack.clone() {
            if resolved.allow_mutating.value {
                p.allow_mutating = true;
            }
            Some(p)
        } else if has_registered_tools {
            Some(build_pack_from_registries(&resolved, &mcp_reg, &ag_reg))
        } else {
            None
        };

        let mut hook_specs: Vec<HookSpec> = active_pack
            .as_ref()
            .map(|p| p.hooks.clone())
            .unwrap_or_default();
        let active_hooks_path = hooks_path
            .map(|p| p.to_path_buf())
            .or_else(|| resolved.hooks_file.value.as_ref().map(PathBuf::from));
        if let Some(hp) = &active_hooks_path {
            if let Ok(raw) = fs::read_to_string(hp) {
                let ext = hp.extension().and_then(|e| e.to_str()).unwrap_or("toml");
                if let Ok(pol) = parse_pack::<HookPolicyPack>(&raw, ext) {
                    hook_specs.extend(pol.hooks);
                }
            }
        }
        let hook_chain = HookChain::new(hook_specs);
        let exec = CompositeExecutor::new();
        let hook_base = pack_path
            .and_then(|p| p.parent())
            .unwrap_or_else(|| Path::new("."));
        let hook_handler = CompositeHookHandler::new()
            .with_base_dir(hook_base)
            .with_multi_provider(Arc::new(multi.clone()))
            .with_host_rpc(Arc::clone(&tty_cb));

        turn += 1;
        ledger.add_evidence(EvidenceItem::new(format!("user:turn_{turn}"), msg));

        if let Some(pack) = active_pack.as_mut() {
            pack.goal = msg.to_string();
            let mut ctx = RuntimeContext {
                decision: &multi,
                frontier: &multi,
                executor: &exec,
                hooks: &hook_chain,
                hook_handler: &hook_handler,
                node_loader,
                recorder: Some(&mut rec),
                session_id: sid.clone(),
                depth: 0,
                active_packs: BTreeSet::from([pack.name.clone()]),
            };
            match run_router_ctx(pack, &sid, &mut ledger, &[], &mut ctx) {
                Ok(res) => {
                    println!(
                        "\ndecflow> path={:?} escalated={:?} cost=${:.6}",
                        res.tool_path, res.escalated, res.telemetry.est_usd
                    );
                    for (k, v) in &res.resolved {
                        println!("  {k}: {v}");
                    }
                    println!();
                }
                Err(e) => println!("\n[error: {e}]\n"),
            }
        } else {
            let mut prompt = ledger.render_input();
            prompt.push_text(&format!("\n\nUSER: {msg}"));
            match multi.generate(&FrontierRequest {
                model: resolved.frontier_model.value.clone(),
                input: prompt,
                thinking_level: Some(resolved.thinking_level.value.clone()),
                provider: Some(resolved.frontier_provider.value.clone()),
                base_url: resolved.frontier_url.value.clone(),
                auth_env: resolved.frontier_auth_env.value.clone(),
            }) {
                Ok(resp) => {
                    println!("\ndecflow ({})> {}\n", resp.model, resp.text);
                    ledger.add_evidence(EvidenceItem::new_model_derived(format!("assistant:turn_{turn}"), resp.text));
                }
                Err(e) => println!("\n[error: {e}]\n"),
            }
        }
    }
    Ok(())
}

fn env_set(primary: &str, fallback: Option<&str>) -> &'static str {
    let ok = env::var(primary).map(|v| !v.trim().is_empty()).unwrap_or(false)
        || fallback.and_then(|f| env::var(f).ok()).map(|v| !v.trim().is_empty()).unwrap_or(false);
    if ok { "set" } else { "unset" }
}

/// Scaffold starter TOML templates (`adk`, `acp`, `llm`, `dag`, `hooks`) in 1 command.
pub fn exec_init(template: &str, out_opt: Option<&Path>) -> Result<()> {
    let content = match template.to_ascii_lowercase().as_str() {
        "adk" => r#"name = "adk_router"
goal = "Route requests dynamically across a Google ADK A2A agent and an ADK/FastMCP Streamable HTTP tool."
decision_model = "gemini-decision-2"
frontier_model = "gemini-4-helium"
max_steps = 4
budget = 20.0
allow_mutating = false
th_stop = 0.85

[[tools]]
id = "adk_specialist_a2a"
description = "Delegate deep research/domain work to remote Google ADK agent over A2A (v1.0 or v0.3 auto)."
kind = "coding_agent"
transport = "a2a"
a2a_mode = "auto"
cost = 3.0
idempotent = true
url = "http://127.0.0.1:8001"

[[tools]]
id = "adk_mcp_tool"
description = "Call a tool exposed by an MCP server (supports stateless 2026-07-28 and legacy 2025-11-25)."
kind = "tool"
transport = "mcp"
mcp_mode = "auto"
mcp_tool = "search_docs"
cost = 1.0
idempotent = true
url = "http://127.0.0.1:8080/mcp"

[tools.slots.scope]
kind = "enum"
instructions = "Which corpus should be searched?"
[tools.slots.scope.values]
internal = "Internal runbooks and specs"
public = "Public documentation"
"#,
        "acp" => r#"name = "acp_coding_router"
goal = "Inspect the repository via local bash first, then delegate scoped changes to an ACP coding harness."
decision_model = "gemini-decision-2"
frontier_model = "gemini-4-helium"
max_steps = 4
budget = 20.0
allow_mutating = false
th_stop = 0.85

[[tools]]
id = "coding_harness"
description = "Invoke target coding harness over bidirectional ACP stdio JSON-RPC."
kind = "coding_agent"
transport = "acp"
cost = 3.0
idempotent = true
timeout_s = 120
cmd = ["fx", "acp"]

[[hooks]]
id = "allow_src_only"
on = ["on_permission_request"]
match_transports = ["acp"]
on_error = "deny"
[hooks.backend]
type = "command"
cmd = ["python3", "-c", "import json,sys; c=json.load(sys.stdin); s=json.dumps(c['payload']); ok=('src/' in s or 'tests/' in s); print(json.dumps({'action':'allow' if ok else 'deny','reason':'path policy'}))"]
"#,
        "llm" => r#"name = "multi_llm_router"
goal = "Pick the right tool or LLM backend (Gemini, Claude, OpenAI/Ollama) for the task."
decision_model = "gemini-decision-2"
frontier_model = "gemini-4-helium"
max_steps = 3
budget = 20.0
allow_mutating = false
th_stop = 0.85

[[tools]]
id = "fast_local_ollama"
description = "Draft quickly using a local Ollama / vLLM OpenAI-compatible model (zero cloud cost)."
kind = "frontier_llm"
model = "ollama/llama3.3"
llm_provider = "openai"
url = "http://127.0.0.1:11434/v1"
cost = 0.5
idempotent = true
prompt = "Give a concise grounded draft using ONLY the evidence below."

[[tools]]
id = "claude_reviewer"
description = "Deep policy/code critique using Anthropic Claude."
kind = "frontier_llm"
model = "claude-sonnet-4-5"
llm_provider = "anthropic"
auth_env = "ANTHROPIC_API_KEY"
cost = 3.0
idempotent = true
prompt = "Critique carefully using ONLY the evidence below."

[[tools]]
id = "gemini_synthesizer"
description = "Structured synthesis using Gemini 4 Helium."
kind = "frontier_llm"
model = "gemini-4-helium"
llm_provider = "gemini"
thinking_level = "low"
cost = 2.0
idempotent = true
prompt = "Return a grounded executive summary using ONLY the evidence below."
"#,
        "hooks" => r#"name = "custom_hook_policy"
[[hooks]]
id = "interactive_or_rpc_gate"
on = ["on_permission_request"]
match_transports = ["acp"]
on_error = "deny"
[hooks.backend]
type = "host_rpc"
"#,
        "dag" => r#"name = "intake_dag"
[config]
decision_model = "gemini-decision-2"
frontier_model = "gemini-4-helium"
thinking_level = "low"
slice_min_chars = 16000
slice_neighbor_window = 1

[[nodes]]
id = "needs_review"
[nodes.check]
kind = "noul"
key = "needs_review"
instructions = "Does this request require compliance or legal review?"
threshold = 0.5
"#,
        other => return Err(anyhow!("unknown template '{other}' (choose: adk, acp, llm, hooks, dag)")),
    };

    if let Some(p) = out_opt {
        fs::write(p, content).with_context(|| format!("writing {}", p.display()))?;
        println!("wrote {}", p.display());
    } else {
        print!("{content}");
    }
    Ok(())
}
