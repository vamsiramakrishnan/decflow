use crate::inline_ui::{inline_confirm, inline_input, inline_multi_select, inline_select};
use anyhow::{anyhow, Result};
use decflow_core::{
    parse_pack, replay_router_with_hooks, resolve_config, A2aPeerRef, AcpHarnessRef, ConfigOverrides,
    DecflowSettings, HookChain, HookPolicyPack, McpServerRef, ResolvedConfig, SessionStore,
};
use decflow_providers::{
    env_config_overrides, fetch_agent_card, list_mcp_tools, CompositeHookHandler, ConfigStore,
    JsonlSessionStore,
};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::Path;

pub fn current_workspace() -> String {
    env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| ".".into())
}

pub fn load_resolved(flags: &ConfigOverrides) -> Result<(ConfigStore, DecflowSettings, ResolvedConfig)> {
    let store = ConfigStore::default_open();
    let user = store.load_settings().map_err(|e| anyhow!(e))?;
    let ws = current_workspace();
    let repo = ConfigStore::load_project(Path::new(&ws)).map_err(|e| anyhow!(e))?;
    let env_ov = env_config_overrides();
    let resolved = resolve_config(&ws, flags, &env_ov, &user, repo.as_ref());
    Ok((store, user, resolved))
}

pub fn apply_setting(settings: &mut DecflowSettings, workspace: &str, per_workspace: bool, key: &str, val: &str) -> Result<()> {
    let opt_str = |s: &str| {
        if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("unset") || s.is_empty() {
            None
        } else {
            Some(s.to_string())
        }
    };
    let parse_bool = |s: &str| -> Result<bool> {
        match s.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(anyhow!("invalid boolean '{s}' (expected true|false)")),
        }
    };

    if per_workspace {
        let ws = settings.workspaces.entry(workspace.to_string()).or_default();
        match key {
            "active_profile" | "profile" => ws.active_profile = opt_str(val),
            "decision_model" => ws.decision_model = opt_str(val),
            "frontier_provider" | "provider" => ws.frontier_provider = opt_str(val),
            "frontier_model" | "model" => ws.frontier_model = opt_str(val),
            "frontier_url" | "url" => ws.frontier_url = opt_str(val),
            "frontier_auth_env" | "auth_env" => ws.frontier_auth_env = opt_str(val),
            "thinking_level" | "effort" => ws.thinking_level = opt_str(val),
            "allow_mutating" => ws.allow_mutating = Some(parse_bool(val)?),
            "hooks_file" | "hooks" => ws.hooks_file = opt_str(val),
            "default_pack" | "pack" => ws.default_pack = opt_str(val),
            other => return Err(anyhow!("unknown workspace config key '{other}'")),
        }
        return Ok(());
    }

    match key {
        "active_profile" | "profile" => settings.active_profile = opt_str(val),
        "decision_model" => settings.decision_model = opt_str(val),
        "frontier_provider" | "provider" => settings.frontier_provider = opt_str(val),
        "frontier_model" | "model" => settings.frontier_model = opt_str(val),
        "frontier_url" | "url" => settings.frontier_url = opt_str(val),
        "frontier_auth_env" | "auth_env" => settings.frontier_auth_env = opt_str(val),
        "thinking_level" | "effort" => settings.thinking_level = opt_str(val),
        "allow_mutating" => settings.allow_mutating = Some(parse_bool(val)?),
        "slice_min_chars" => settings.slice_min_chars = Some(val.parse().map_err(|_| anyhow!("expected integer"))?),
        "slice_neighbor_window" => settings.slice_neighbor_window = Some(val.parse().map_err(|_| anyhow!("expected integer"))?),
        "hooks_file" | "hooks" => settings.hooks_file = opt_str(val),
        "default_pack" | "pack" => settings.default_pack = opt_str(val),
        other => return Err(anyhow!("unknown config key '{other}'")),
    }
    Ok(())
}

pub fn get_config_value(res: &ResolvedConfig, key: &str) -> Result<Value> {
    let v = match key {
        "workspace" => json!({"value": res.workspace, "source": "runtime"}),
        "workspace_trusted" => json!({"value": res.workspace_trusted, "source": "user"}),
        "active_profile" | "profile" => json!(res.active_profile),
        "decision_model" => json!(res.decision_model),
        "frontier_provider" | "provider" => json!(res.frontier_provider),
        "frontier_model" | "model" => json!(res.frontier_model),
        "frontier_url" | "url" => json!(res.frontier_url),
        "frontier_auth_env" | "auth_env" => json!(res.frontier_auth_env),
        "thinking_level" | "effort" => json!(res.thinking_level),
        "allow_mutating" => json!(res.allow_mutating),
        "slice_min_chars" => json!(res.slice_min_chars),
        "slice_neighbor_window" => json!(res.slice_neighbor_window),
        "hooks_file" | "hooks" => json!(res.hooks_file),
        "default_pack" | "pack" => json!(res.default_pack),
        other => return Err(anyhow!("unknown config key '{other}'")),
    };
    Ok(v)
}

pub fn print_resolved_human(res: &ResolvedConfig) {
    println!("workspace:         {} (trusted={})", res.workspace, res.workspace_trusted);
    println!("frontier_provider: {} [{}]", res.frontier_provider.value, res.frontier_provider.source.as_str());
    println!("frontier_model:    {} [{}]", res.frontier_model.value, res.frontier_model.source.as_str());
    println!("decision_model:    {} [{}]", res.decision_model.value, res.decision_model.source.as_str());
    println!("thinking_level:    {} [{}]", res.thinking_level.value, res.thinking_level.source.as_str());
    println!("frontier_url:      {} [{}]", res.frontier_url.value.as_deref().unwrap_or("(default)"), res.frontier_url.source.as_str());
    println!("frontier_auth_env: {} [{}]", res.frontier_auth_env.value.as_deref().unwrap_or("(default)"), res.frontier_auth_env.source.as_str());
    println!("allow_mutating:    {} [{}]", res.allow_mutating.value, res.allow_mutating.source.as_str());
    println!("hooks_file:        {} [{}]", res.hooks_file.value.as_deref().unwrap_or("(none)"), res.hooks_file.source.as_str());
    println!("default_pack:      {} [{}]", res.default_pack.value.as_deref().unwrap_or("(none)"), res.default_pack.source.as_str());
    println!("slice_min_chars:   {} [{}]", res.slice_min_chars.value, res.slice_min_chars.source.as_str());
    println!("slice_window:      ±{} [{}]", res.slice_neighbor_window.value, res.slice_neighbor_window.source.as_str());
    for w in &res.warnings {
        println!("warning: {w}");
    }
}

pub fn format_status_line(res: &ResolvedConfig, store: &ConfigStore) -> String {
    let mcp_n = store.load_mcp().map(|m| m.servers.len()).unwrap_or(0);
    let ag = store.load_agents().unwrap_or_default();
    let prof = res.active_profile.value.as_deref().unwrap_or("default");
    format!(
        "[{prof} · {} → {}:{} · mcp={mcp_n} · a2a={} · acp={} · mutating={}]",
        res.decision_model.value,
        res.frontier_model.value,
        res.thinking_level.value,
        ag.a2a_peers.len(),
        ag.acp_harnesses.len(),
        res.allow_mutating.value
    )
}

/// Interactive `/config` menu (inline arrow-key picker, preserves scrollback).
pub fn interactive_config(store: &ConfigStore) -> Result<()> {
    let mut settings = store.load_settings().map_err(|e| anyhow!(e))?;
    let ws = current_workspace();
    let repo = ConfigStore::load_project(Path::new(&ws)).map_err(|e| anyhow!(e))?;
    let res = resolve_config(&ws, &ConfigOverrides::default(), &env_config_overrides(), &settings, repo.as_ref());

    let choices = vec![
        format!("Frontier provider / model  ({}/{})", res.frontier_provider.value, res.frontier_model.value),
        format!("Reasoning effort           ({})", res.thinking_level.value),
        format!("Decision model             ({})", res.decision_model.value),
        format!("Hooks policy file          ({})", res.hooks_file.value.as_deref().unwrap_or("none")),
        format!("Allow mutating tools       ({})", res.allow_mutating.value),
        format!("Workspace trust            ({})", if res.workspace_trusted { "trusted" } else { "untrusted" }),
        "Show resolved layers (all sources)".into(),
    ];
    let Some(idx) = inline_select("Configure decflow", &choices, 0)? else {
        return Ok(());
    };
    match idx {
        0 => interactive_model(store)?,
        1 => interactive_effort(store)?,
        2 => {
            let m = inline_input("Decision model ID", &res.decision_model.value)?;
            apply_setting(&mut settings, &ws, false, "decision_model", &m)?;
            store.save_settings(&settings).map_err(|e| anyhow!(e))?;
            println!("saved decision_model={m}");
        }
        3 => {
            let h = inline_input("Hooks policy TOML path (or 'none')", res.hooks_file.value.as_deref().unwrap_or(""))?;
            let per_ws = inline_confirm("Save for this workspace only?", false)?;
            apply_setting(&mut settings, &ws, per_ws, "hooks_file", &h)?;
            store.save_settings(&settings).map_err(|e| anyhow!(e))?;
            println!("saved hooks_file={h}");
        }
        4 => {
            let next = !res.allow_mutating.value;
            let per_ws = inline_confirm(&format!("Set allow_mutating={next} for this workspace only?"), true)?;
            apply_setting(&mut settings, &ws, per_ws, "allow_mutating", if next { "true" } else { "false" })?;
            store.save_settings(&settings).map_err(|e| anyhow!(e))?;
            println!("saved allow_mutating={next}");
        }
        5 => {
            if res.workspace_trusted {
                if inline_confirm(&format!("Revoke trust for '{ws}'?"), false)? {
                    settings.trusted_workspaces.retain(|p| p != &ws);
                    store.save_settings(&settings).map_err(|e| anyhow!(e))?;
                    println!("revoked trust for {ws}");
                }
            } else if inline_confirm(&format!("Trust repo config `.decflow.toml` in '{ws}'?"), false)? {
                settings.trusted_workspaces.push(ws.clone());
                store.save_settings(&settings).map_err(|e| anyhow!(e))?;
                println!("trusted {ws}");
            }
        }
        _ => print_resolved_human(&res),
    }
    Ok(())
}

/// Interactive `/model` picker (provider + model + optional custom URL + `auth_env` status).
pub fn interactive_model(store: &ConfigStore) -> Result<()> {
    let mut settings = store.load_settings().map_err(|e| anyhow!(e))?;
    let ws = current_workspace();
    let providers = vec![
        format!("gemini     (GEMINI_API_KEY={})", key_badge("GEMINI_API_KEY", Some("GOOGLE_API_KEY"))),
        format!("openai     (OPENAI_API_KEY={}, incl. OpenRouter/vLLM/Ollama)", key_badge("OPENAI_API_KEY", None)),
        format!("anthropic  (ANTHROPIC_API_KEY={})", key_badge("ANTHROPIC_API_KEY", None)),
    ];
    let Some(pidx) = inline_select("Select frontier LLM provider", &providers, 0)? else {
        return Ok(());
    };
    let (prov, suggested) = match pidx {
        1 => ("openai", vec!["gpt-4.1", "o4-mini", "ollama/llama3.3", "Custom model ID"]),
        2 => ("anthropic", vec!["claude-sonnet-4-5", "claude-opus-4-5", "Custom model ID"]),
        _ => ("gemini", vec!["gemini-4-helium", "gemini-4-hydrogen", "gemini-4-carbon", "Custom model ID"]),
    };
    let m_items: Vec<String> = suggested.iter().map(|s| s.to_string()).collect();
    let Some(midx) = inline_select(&format!("Select {prov} model"), &m_items, 0)? else {
        return Ok(());
    };
    let model = if midx == suggested.len() - 1 {
        inline_input("Model ID", "")?
    } else {
        suggested[midx].to_string()
    };
    let default_url = if model.starts_with("ollama/") { "http://127.0.0.1:11434/v1" } else { "" };
    let url = inline_input("Custom base URL (blank for provider default)", default_url)?;
    let auth_env = inline_input("API key env var name (blank for default, never paste key)", "")?;
    let per_ws = inline_confirm("Save for this workspace only?", false)?;

    apply_setting(&mut settings, &ws, per_ws, "frontier_provider", prov)?;
    apply_setting(&mut settings, &ws, per_ws, "frontier_model", &model)?;
    apply_setting(&mut settings, &ws, per_ws, "frontier_url", if url.is_empty() { "none" } else { &url })?;
    apply_setting(&mut settings, &ws, per_ws, "frontier_auth_env", if auth_env.is_empty() { "none" } else { &auth_env })?;
    store.save_settings(&settings).map_err(|e| anyhow!(e))?;
    println!("switched to {prov}/{model} (saved to {})", store.settings_path().display());
    Ok(())
}

/// Interactive `/effort` picker.
pub fn interactive_effort(store: &ConfigStore) -> Result<()> {
    let mut settings = store.load_settings().map_err(|e| anyhow!(e))?;
    let ws = current_workspace();
    let levels = vec![
        "low     (validated default: fastest, halves thought tokens)".into(),
        "medium  (balanced reasoning depth)".into(),
        "high    (maximum reasoning budget)".into(),
        "default (provider default)".into(),
    ];
    let Some(idx) = inline_select("Select reasoning effort (thinking_level)", &levels, 0)? else {
        return Ok(());
    };
    let chosen = ["low", "medium", "high", "default"][idx];
    apply_setting(&mut settings, &ws, false, "thinking_level", chosen)?;
    store.save_settings(&settings).map_err(|e| anyhow!(e))?;
    println!("saved thinking_level={chosen}");
    Ok(())
}

/// Interactive `/mcp [list|add|remove]` configurator with live `tools/list` probe.
pub fn interactive_mcp(store: &ConfigStore, args: &str) -> Result<()> {
    let mut reg = store.load_mcp().map_err(|e| anyhow!(e))?;
    let sub = args.trim().split_whitespace().next().unwrap_or("list");
    match sub {
        "add" => {
            let name = inline_input("Server name", "my_mcp")?;
            let kinds = vec!["Streamable HTTP URL (incl. FastMCP / ADK SSE)".into(), "Local stdio command".into()];
            let Some(kidx) = inline_select("MCP transport", &kinds, 0)? else { return Ok(()); };
            let (url, cmd, mode, auth_env) = if kidx == 0 {
                let u = inline_input("MCP HTTP URL", "http://127.0.0.1:8080/mcp")?;
                let modes = vec!["auto".into(), "stateless".into(), "legacy".into()];
                let midx = inline_select("MCP handshake mode", &modes, 0)?.unwrap_or(0);
                let ae = inline_input("Bearer token env var (blank for none)", "")?;
                (Some(u), vec![], modes[midx].clone(), if ae.is_empty() { None } else { Some(ae) })
            } else {
                let c = inline_input("Stdio command (space-separated)", "python3 mcp_server.py")?;
                let tokens: Vec<String> = c.split_whitespace().map(|s| s.to_string()).collect();
                (None, tokens, "legacy".into(), None)
            };

            let mut discovered: Vec<String> = Vec::new();
            if inline_confirm("Probe server now with `tools/list`?", true)? {
                match list_mcp_tools(&cmd, url.as_deref(), &mode, auth_env.as_deref()) {
                    Ok(v) => {
                        if let Some(arr) = v.get("tools").and_then(|x| x.as_array()) {
                            for t in arr {
                                if let Some(n) = t.get("name").and_then(|x| x.as_str()) {
                                    discovered.push(n.to_string());
                                }
                            }
                        }
                        println!("discovered {} tool(s): {:?}", discovered.len(), discovered);
                    }
                    Err(e) => println!("probe failed ({e}); saving without discovered tool list"),
                }
            }
            let (tools, idempotent_tools) = if !discovered.is_empty() {
                let defaults = vec![true; discovered.len()];
                let picked = inline_multi_select("Expose tools", &discovered, &defaults)?.unwrap_or_default();
                let chosen: Vec<String> = picked.into_iter().map(|i| discovered[i].clone()).collect();
                let idem_def = vec![false; chosen.len()];
                let idem_idx = inline_multi_select("Mark safe to re-run (idempotent)", &chosen, &idem_def)?.unwrap_or_default();
                let idem: Vec<String> = idem_idx.into_iter().map(|i| chosen[i].clone()).collect();
                (chosen, idem)
            } else {
                let t = inline_input("Tool name(s), comma-separated (blank for server name)", "")?;
                let list: Vec<String> = t.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
                (list, vec![])
            };
            let description = inline_input("Short description", "")?;
            reg.servers.retain(|s| s.name != name);
            reg.servers.push(McpServerRef { name: name.clone(), cmd, url, mode, auth_env, tools, idempotent_tools, description });
            store.save_mcp(&reg).map_err(|e| anyhow!(e))?;
            println!("saved MCP server '{name}' -> {}", store.mcp_path().display());
        }
        "remove" | "rm" => {
            let names: Vec<String> = reg.servers.iter().map(|s| s.name.clone()).collect();
            if let Some(i) = inline_select("Remove MCP server", &names, 0)? {
                let removed = reg.servers.remove(i);
                store.save_mcp(&reg).map_err(|e| anyhow!(e))?;
                println!("removed '{}'", removed.name);
            }
        }
        _ => {
            if reg.servers.is_empty() {
                println!("No MCP servers registered yet. Run `/mcp add` or `decflow mcp add`.");
            } else {
                for s in &reg.servers {
                    let target = s.url.clone().unwrap_or_else(|| s.cmd.join(" "));
                    println!("  {}  [{}]  {}  tools={:?}", s.name, s.mode, target, s.tools);
                }
            }
        }
    }
    Ok(())
}

/// Interactive `/a2a [list|add|remove]` configurator with live Agent Card fetch (ADK compatible).
pub fn interactive_a2a(store: &ConfigStore, args: &str) -> Result<()> {
    let mut reg = store.load_agents().map_err(|e| anyhow!(e))?;
    let sub = args.trim().split_whitespace().next().unwrap_or("list");
    match sub {
        "add" => {
            let url = inline_input("A2A peer URL (e.g. Google ADK to_a2a())", "http://127.0.0.1:8001")?;
            let auth_env = inline_input("Bearer token env var (blank for none)", "")?;
            let ae_opt = if auth_env.is_empty() { None } else { Some(auth_env) };
            let mut auto_name = "a2a_peer".to_string();
            let mut auto_desc = String::new();
            match fetch_agent_card(&url, ae_opt.as_deref()) {
                Ok(card) => {
                    if let Some(n) = card.get("name").and_then(|v| v.as_str()) {
                        auto_name = n.to_string();
                    }
                    if let Some(d) = card.get("description").and_then(|v| v.as_str()) {
                        auto_desc = d.to_string();
                    }
                    println!("fetched Agent Card: name={auto_name}");
                }
                Err(e) => println!("card fetch skipped ({e})"),
            }
            let name = inline_input("Peer name", &auto_name)?;
            let modes = vec!["auto (v1.0 -> legacy v0.3)".into(), "v1".into(), "legacy".into()];
            let midx = inline_select("A2A mode", &modes, 0)?.unwrap_or(0);
            let mode = ["auto", "v1", "legacy"][midx].to_string();
            let cid = inline_input("Optional contextId (maps to ADK session)", "")?;
            let description = inline_input("Short description", &auto_desc)?;
            reg.a2a_peers.retain(|p| p.name != name);
            reg.a2a_peers.push(A2aPeerRef {
                name: name.clone(),
                url,
                mode,
                context_id: if cid.is_empty() { None } else { Some(cid) },
                auth_env: ae_opt,
                description,
            });
            store.save_agents(&reg).map_err(|e| anyhow!(e))?;
            println!("saved A2A peer '{name}' -> {}", store.agents_path().display());
        }
        "remove" | "rm" => {
            let names: Vec<String> = reg.a2a_peers.iter().map(|p| p.name.clone()).collect();
            if let Some(i) = inline_select("Remove A2A peer", &names, 0)? {
                let removed = reg.a2a_peers.remove(i);
                store.save_agents(&reg).map_err(|e| anyhow!(e))?;
                println!("removed '{}'", removed.name);
            }
        }
        _ => {
            if reg.a2a_peers.is_empty() {
                println!("No A2A peers registered yet. Run `/a2a add` or `decflow a2a add`.");
            } else {
                for p in &reg.a2a_peers {
                    println!("  {}  [{}]  {}", p.name, p.mode, p.url);
                }
            }
        }
    }
    Ok(())
}

/// Interactive `/acp [list|add|remove]` configurator for target coding harnesses.
pub fn interactive_acp(store: &ConfigStore, args: &str) -> Result<()> {
    let mut reg = store.load_agents().map_err(|e| anyhow!(e))?;
    let sub = args.trim().split_whitespace().next().unwrap_or("list");
    match sub {
        "add" => {
            let presets = vec![
                "fx acp".into(),
                "gemini --acp".into(),
                "claude-agent-acp".into(),
                "Custom ACP command".into(),
            ];
            let Some(idx) = inline_select("Target ACP coding harness", &presets, 0)? else { return Ok(()); };
            let cmd_str = if idx == 3 {
                inline_input("ACP command (space-separated)", "")?
            } else {
                presets[idx].clone()
            };
            let cmd: Vec<String> = cmd_str.split_whitespace().map(|s| s.to_string()).collect();
            let default_name = cmd.first().cloned().unwrap_or_else(|| "coder".into());
            let name = inline_input("Alias name", &default_name)?;
            let hooks = inline_input("Optional hooks policy TOML path", "")?;
            let description = inline_input("Short description", &format!("Coding harness: {cmd_str}"))?;
            reg.acp_harnesses.retain(|a| a.name != name);
            reg.acp_harnesses.push(AcpHarnessRef {
                name: name.clone(),
                cmd,
                cwd: None,
                timeout_s: Some(120),
                hooks_file: if hooks.is_empty() { None } else { Some(hooks) },
                description,
            });
            store.save_agents(&reg).map_err(|e| anyhow!(e))?;
            println!("saved ACP harness '{name}' -> {}", store.agents_path().display());
        }
        "remove" | "rm" => {
            let names: Vec<String> = reg.acp_harnesses.iter().map(|a| a.name.clone()).collect();
            if let Some(i) = inline_select("Remove ACP harness", &names, 0)? {
                let removed = reg.acp_harnesses.remove(i);
                store.save_agents(&reg).map_err(|e| anyhow!(e))?;
                println!("removed '{}'", removed.name);
            }
        }
        _ => {
            if reg.acp_harnesses.is_empty() {
                println!("No ACP harnesses registered yet. Run `/acp add` or `decflow acp add`.");
            } else {
                for a in &reg.acp_harnesses {
                    println!("  {}  cmd={:?}  hooks={:?}", a.name, a.cmd, a.hooks_file);
                }
            }
        }
    }
    Ok(())
}

/// Interactive `/hooks [show|test <session_id>|set <path>]` with shadow-mode replay preview!
pub fn interactive_hooks(store: &ConfigStore, args: &str) -> Result<()> {
    let parts: Vec<&str> = args.trim().split_whitespace().collect();
    let sub = parts.first().copied().unwrap_or("show");
    let mut settings = store.load_settings().map_err(|e| anyhow!(e))?;
    let ws = current_workspace();

    match sub {
        "set" => {
            let p = if let Some(path) = parts.get(1) {
                path.to_string()
            } else {
                inline_input("Hooks policy TOML path (or 'none')", "")?
            };
            apply_setting(&mut settings, &ws, false, "hooks_file", &p)?;
            store.save_settings(&settings).map_err(|e| anyhow!(e))?;
            println!("saved hooks_file={p}");
        }
        "test" => {
            let sid = if let Some(s) = parts.get(1) {
                s.to_string()
            } else {
                let sess: Vec<String> = JsonlSessionStore::list_sessions()
                    .into_iter()
                    .map(|(id, _, _)| id)
                    .collect();
                let Some(i) = inline_select("Pick saved session for shadow replay", &sess, 0)? else { return Ok(()); };
                sess[i].clone()
            };
            let hp = settings
                .hooks_file
                .clone()
                .ok_or_else(|| anyhow!("no hooks_file configured; run `/hooks set <policy.toml>` first"))?;
            let raw = fs::read_to_string(&hp)?;
            let ext = Path::new(&hp).extension().and_then(|e| e.to_str()).unwrap_or("toml");
            let pol: HookPolicyPack = parse_pack(&raw, ext).map_err(|e| anyhow!(e))?;
            let chain = HookChain::new(pol.hooks);
            let handler = CompositeHookHandler::new()
                .with_base_dir(Path::new(&hp).parent().unwrap_or_else(|| Path::new(".")));
            let sstore = JsonlSessionStore::open(&sid).map_err(|e| anyhow!(e))?;
            let events = sstore.load_all().map_err(|e| anyhow!(e))?;
            let rep = replay_router_with_hooks("shadow", &events, &chain, &handler);
            println!(
                "shadow replay ({sid}, {} events): would_allow={} would_deny={} would_escalate={}",
                rep.total_events, rep.would_allow, rep.would_deny, rep.would_escalate
            );
        }
        _ => {
            println!("active hooks_file: {}", settings.hooks_file.as_deref().unwrap_or("(none)"));
            println!("commands: /hooks set <policy.toml> | /hooks test [session_id]");
        }
    }
    Ok(())
}

/// Interactive `/profile [list|use <name>|save <name>]`.
pub fn interactive_profile(store: &ConfigStore, args: &str) -> Result<()> {
    let parts: Vec<&str> = args.trim().split_whitespace().collect();
    let sub = parts.first().copied().unwrap_or("list");
    let mut settings = store.load_settings().map_err(|e| anyhow!(e))?;
    let ws = current_workspace();

    match sub {
        "use" => {
            let name = match parts.get(1) {
                Some(n) => n.to_string(),
                None => {
                    let list = store.list_profiles();
                    if list.is_empty() {
                        println!("No profiles saved yet under {}", store.profiles_dir().display());
                        return Ok(());
                    }
                    let Some(i) = inline_select("Switch profile", &list, 0)? else { return Ok(()); };
                    list[i].clone()
                }
            };
            let _ = store.load_profile(&name).map_err(|e| anyhow!(e))?;
            apply_setting(&mut settings, &ws, false, "active_profile", &name)?;
            store.save_settings(&settings).map_err(|e| anyhow!(e))?;
            println!("active profile set to '{name}'");
        }
        "save" => {
            let name = match parts.get(1) {
                Some(n) => n.to_string(),
                None => inline_input("Profile name", "default")?,
            };
            let res = resolve_config(&ws, &ConfigOverrides::default(), &env_config_overrides(), &settings, None);
            let content = format!(
                "frontier_provider = {:?}\nfrontier_model = {:?}\ndecision_model = {:?}\nthinking_level = {:?}\nallow_mutating = {}\n",
                res.frontier_provider.value,
                res.frontier_model.value,
                res.decision_model.value,
                res.thinking_level.value,
                res.allow_mutating.value
            );
            let path = store.save_profile(&name, &content).map_err(|e| anyhow!(e))?;
            println!("saved profile '{name}' -> {}", path.display());
        }
        _ => {
            let list = store.list_profiles();
            if list.is_empty() {
                println!("No profiles saved under {}. Use `/profile save <name>`.", store.profiles_dir().display());
            } else {
                for n in list {
                    let mark = if settings.active_profile.as_deref() == Some(n.as_str()) { "*" } else { " " };
                    println!(" {mark} {n}");
                }
            }
        }
    }
    Ok(())
}

fn key_badge(primary: &str, fallback: Option<&str>) -> &'static str {
    let ok = env::var(primary).map(|v| !v.trim().is_empty()).unwrap_or(false)
        || fallback.and_then(|f| env::var(f).ok()).map(|v| !v.trim().is_empty()).unwrap_or(false);
    if ok { "set" } else { "unset" }
}
