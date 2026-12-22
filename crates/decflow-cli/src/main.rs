use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use decflow_core::{
    binary_normalized_entropy, normalized_entropy, parse_pack, replay_router, run_cascade,
    run_domain_pack, run_router_with_resume, top_margin, AxisSpec, CascadePack, DecisionAnswer,
    DecisionProvider, DecisionQuestion, DecisionRequest, DomainPackSpec, EvidenceItem,
    ProvenanceLedger, RouterPack, SessionRecorder, SessionStore, Telemetry, DELEGATE_PROTOCOL,
    UNABLE_TO_DETERMINE,
};
use decflow_providers::{
    fetch_agent_card, list_mcp_tools, CompositeExecutor, GeminiProvider, JsonlSessionStore,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "decflow",
    version,
    about = "Tiny, open, native, durable decision-model harness CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// One-shot closed-set decision returning calibrated conf, margin, norm_entropy, and cost.
    Decide {
        /// File path, '-' for stdin, or inline text.
        #[arg(long)]
        input: String,
        #[arg(long)]
        question: String,
        /// JSON object mapping option_id -> criterion description.
        #[arg(long)]
        options: String,
        #[arg(long, default_value = "gemini-decision-2")]
        model: String,
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Run a declarative CascadePack (TOML/JSON) with 1 batched fast call + optional sliced frontier call.
    Cascade {
        #[arg(long)]
        pack: PathBuf,
        #[arg(long)]
        input: String,
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Run a declarative RouterPack (TOML/JSON) where the tool itself is a closed-set choice.
    Route {
        #[arg(long)]
        pack: PathBuf,
        #[arg(long)]
        input: String,
        #[arg(long)]
        goal: Option<String>,
        #[arg(long)]
        allow_mutating: bool,
        #[arg(long)]
        session: Option<String>,
        /// Resume a saved durable session (skips already-completed tools/steps).
        #[arg(long)]
        resume: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Zero-network deterministic replay of a saved durable session log.
    Replay {
        session_id: String,
        #[arg(long, default_value = "replayed")]
        pack: String,
    },
    /// Inspect and discover tools on local stdio or remote HTTP MCP servers.
    Mcp {
        #[command(subcommand)]
        sub: McpCmd,
    },
    /// Inspect remote Agent2Agent (A2A v1.0) peers.
    A2a {
        #[command(subcommand)]
        sub: A2aCmd,
    },
    /// Run a declarative recursive DomainPackSpec (TOML/JSON) with schema expansion & VoI gating.
    Run {
        #[arg(long)]
        pack: PathBuf,
        #[arg(long)]
        input: String,
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Run as a stdio JSON-RPC 2.0 server (ACP-style) for editors, scripts, and coding agents.
    Serve,
    /// Inspect durable append-only sessions under ~/.decflow/sessions/.
    Sessions {
        #[command(subcommand)]
        sub: SessionsCmd,
    },
    /// Fast zero-network runtime status probe.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Health checks for credentials, sessions dir, and optional live API ping.
    Doctor {
        #[arg(long)]
        live: bool,
        #[arg(long)]
        json: bool,
    },
    /// Print machine-readable wire/pack contract schemas for coding agents.
    Schema,
}

#[derive(Subcommand)]
enum McpCmd {
    /// Call `tools/list` on an MCP server (stdio via --cmd or HTTP via --url).
    List {
        /// Command tokens for stdio MCP server (e.g. --cmd python --cmd server.py).
        #[arg(long)]
        cmd: Vec<String>,
        /// HTTP endpoint URL for Streamable HTTP MCP server.
        #[arg(long)]
        url: Option<String>,
        /// Handshake mode: auto | stateless (2026-07-28) | legacy (2025-11-25).
        #[arg(long, default_value = "auto")]
        mode: String,
        /// Optional env var holding Bearer token for HTTP MCP server.
        #[arg(long)]
        auth_env: Option<String>,
    },
}

#[derive(Subcommand)]
enum A2aCmd {
    /// Fetch a remote A2A Agent Card (`/.well-known/agent-card.json`).
    Card {
        url: String,
        #[arg(long)]
        auth_env: Option<String>,
    },
}

#[derive(Subcommand)]
enum SessionsCmd {
    /// List saved session IDs and event counts.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show all events in a saved session log.
    Show {
        id: String,
    },
}

fn load_input(target: &str) -> Result<(String, String, String)> {
    if target == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).context("reading stdin")?;
        return Ok(("stdin".into(), "stdin".into(), buf));
    }
    let is_path = !target.contains('\n') && !target.contains('\0') && target.len() <= 4096 && {
        let p = Path::new(target);
        p.exists() && p.is_file()
    };
    if is_path {
        let p = Path::new(target);
        let text = fs::read_to_string(p).with_context(|| format!("reading file {}", p.display()))?;
        let id = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string();
        let src = format!(
            "file:{}",
            p.file_name().and_then(|s| s.to_str()).unwrap_or(target)
        );
        Ok((id, src, text))
    } else {
        Ok(("inline".into(), "inline".into(), target.to_string()))
    }
}

fn load_toml_or_json<T: for<'de> serde::Deserialize<'de>>(path: &Path) -> Result<T> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading pack {}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("toml");
    parse_pack(&raw, ext).map_err(|e| anyhow!("{}: {e}", path.display()))
}

fn exec_decide(
    input: &str,
    question: &str,
    options: BTreeMap<String, String>,
    model: &str,
    session_opt: Option<String>,
) -> Result<Value> {
    let (id, source, text) = load_input(input)?;
    let provider = GeminiProvider::from_env().map_err(|e| anyhow!(e))?;
    let mut questions = BTreeMap::new();
    questions.insert(
        "decision".to_string(),
        DecisionQuestion::Choice {
            instructions: question.to_string(),
            criteria: options,
        },
    );
    let res = provider
        .decide(&DecisionRequest {
            model: model.to_string(),
            input: text,
            questions,
        })
        .map_err(|e| anyhow!(e))?;

    let mut telemetry = Telemetry::default();
    telemetry.record_decision(model, &res.usage);

    let (choice, conf, margin, ne, probs) = match res.answers.get("decision") {
        Some(DecisionAnswer::Choice {
            choice,
            confidence,
            probabilities,
        }) => {
            let (_, m) = top_margin(probabilities);
            let e = if probabilities.is_empty() {
                binary_normalized_entropy(*confidence)
            } else {
                normalized_entropy(probabilities)
            };
            (choice.clone(), *confidence, m, e, probabilities.clone())
        }
        _ => return Err(anyhow!("provider returned unexpected answer type")),
    };

    let sid = session_opt.unwrap_or_else(JsonlSessionStore::new_session_id);
    if let Ok(mut store) = JsonlSessionStore::open(&sid) {
        if let Ok(mut rec) = SessionRecorder::new(&sid, &mut store) {
            let _ = rec.emit(
                "decide",
                json!({
                    "id": id,
                    "source": source,
                    "choice": choice,
                    "conf": conf,
                    "margin": margin,
                    "norm_entropy": ne,
                    "telemetry": telemetry.rounded(),
                }),
            );
        }
    }

    Ok(json!({
        "session_id": sid,
        "id": id,
        "model": model,
        "choice": choice,
        "conf": round4(conf),
        "margin": round4(margin),
        "norm_entropy": round4(ne),
        "probabilities": probs,
        "telemetry": telemetry.rounded(),
    }))
}

fn exec_cascade(pack_path: &Path, input: &str, session_opt: Option<String>, verbose: bool) -> Result<Value> {
    let pack: CascadePack = load_toml_or_json(pack_path)?;
    let (id, source, text) = load_input(input)?;
    let mut ledger = ProvenanceLedger::new();
    ledger.add_evidence(EvidenceItem::new(source, text));
    let provider = GeminiProvider::from_env().map_err(|e| anyhow!(e))?;
    let mut res = run_cascade(&pack, &mut ledger, &provider, &provider).map_err(|e| anyhow!(e))?;
    if !verbose {
        res.trace.clear();
    }
    let sid = session_opt.unwrap_or_else(JsonlSessionStore::new_session_id);
    if let Ok(mut store) = JsonlSessionStore::open(&sid) {
        if let Ok(mut rec) = SessionRecorder::new(&sid, &mut store) {
            let _ = rec.emit("cascade", json!({"id": id, "pack": pack.name, "telemetry": res.telemetry, "flagged": res.flagged_checks}));
        }
    }
    Ok(json!({
        "session_id": sid,
        "id": id,
        "result": res,
    }))
}

fn exec_route(
    pack_path: &Path,
    input: &str,
    goal_override: Option<String>,
    allow_mutating: bool,
    session_opt: Option<String>,
    resume_opt: Option<String>,
    verbose: bool,
) -> Result<Value> {
    let mut pack: RouterPack = load_toml_or_json(pack_path)?;
    if let Some(g) = goal_override {
        pack.goal = g;
    }
    if allow_mutating {
        pack.allow_mutating = true;
    }
    let base_dir = pack_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    let (id, source, text) = load_input(input)?;
    let mut ledger = ProvenanceLedger::new();
    ledger.add_evidence(EvidenceItem::new(source, text));

    let provider = GeminiProvider::from_env().map_err(|e| anyhow!(e))?;
    let exec = CompositeExecutor;
    let sid = resume_opt
        .clone()
        .or(session_opt)
        .unwrap_or_else(JsonlSessionStore::new_session_id);
    let mut store = JsonlSessionStore::open(&sid).map_err(|e| anyhow!(e))?;
    let resume_events = if resume_opt.is_some() {
        store.load_all().map_err(|e| anyhow!(e))?
    } else {
        Vec::new()
    };
    let mut rec = SessionRecorder::new(&sid, &mut store).map_err(|e| anyhow!(e))?;

    let loader = |rel: &str| {
        let p = Path::new(rel);
        let full = if p.is_absolute() { p.to_path_buf() } else { base_dir.join(p) };
        load_toml_or_json::<CascadePack>(&full)
            .map_err(|e| decflow_core::ProviderError::Tool("cascade_loader".into(), e.to_string()))
    };

    let res = run_router_with_resume(
        &pack,
        &id,
        &mut ledger,
        &provider,
        &provider,
        &exec,
        &loader,
        &resume_events,
        Some(&mut rec),
    )
    .map_err(|e| anyhow!(e))?;

    let mut out = json!({
        "session_id": sid,
        "resumed_events": resume_events.len(),
        "id": id,
        "result": res,
    });
    if verbose {
        out["trace"] = serde_json::to_value(ledger.trace()).unwrap_or(Value::Null);
    }
    Ok(out)
}

fn exec_run(pack_path: &Path, input: &str, session_opt: Option<String>, verbose: bool) -> Result<Value> {
    let pack: DomainPackSpec = load_toml_or_json(pack_path)?;
    let (id, _source, text) = load_input(input)?;
    let provider = GeminiProvider::from_env().map_err(|e| anyhow!(e))?;
    let noop_oracle = |_ax: &AxisSpec| UNABLE_TO_DETERMINE.to_string();
    let mut res = run_domain_pack(&pack, &id, &text, &provider, &noop_oracle).map_err(|e| anyhow!(e))?;
    if !verbose {
        res.trace.clear();
    }
    let sid = session_opt.unwrap_or_else(JsonlSessionStore::new_session_id);
    if let Ok(mut store) = JsonlSessionStore::open(&sid) {
        if let Ok(mut rec) = SessionRecorder::new(&sid, &mut store) {
            let _ = rec.emit("run", json!({"id": id, "pack": pack.name, "emitted_codes": res.emitted_codes, "telemetry": res.telemetry}));
        }
    }
    Ok(json!({
        "session_id": sid,
        "id": id,
        "result": res,
    }))
}

fn build_status() -> Value {
    let key_set = env::var("GEMINI_API_KEY")
        .or_else(|_| env::var("GOOGLE_API_KEY"))
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    let sessions_dir = JsonlSessionStore::default_root();
    let sessions_count = JsonlSessionStore::list_sessions().len();
    json!({
        "name": "decflow",
        "version": env!("CARGO_PKG_VERSION"),
        "protocol": DELEGATE_PROTOCOL,
        "transports": ["subprocess", "bash", "mcp", "acp", "a2a"],
        "default_decision_model": "gemini-decision-2",
        "default_frontier_model": "gemini-4-helium",
        "default_thinking_level": "low",
        "default_slice_min_chars": 16000,
        "default_slice_neighbor_window": 1,
        "gemini_api_key_set": key_set,
        "sessions_dir": sessions_dir.display().to_string(),
        "saved_sessions": sessions_count,
    })
}

fn serve_stdio() -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":e.to_string()}});
                writeln!(stdout, "{err}")?;
                stdout.flush()?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(json!({}));

        let result: Result<Value> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2026-01",
                "serverInfo": {"name": "decflow", "version": env!("CARGO_PKG_VERSION")},
                "capabilities": {"methods": ["status", "decide", "cascade", "route", "replay", "run", "schema"]},
            })),
            "status" => Ok(build_status()),
            "schema" => Ok(build_schema()),
            "decide" => {
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let question = params.get("question").and_then(|v| v.as_str()).unwrap_or("");
                let model = params.get("model").and_then(|v| v.as_str()).unwrap_or("gemini-decision-2");
                let opts: BTreeMap<String, String> = params
                    .get("options")
                    .cloned()
                    .ok_or_else(|| anyhow!("missing 'options'"))
                    .and_then(|v| serde_json::from_value(v).map_err(|e| anyhow!(e)))?;
                exec_decide(input, question, opts, model, None)
            }
            "cascade" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                exec_cascade(&pack, input, None, verbose)
            }
            "route" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let goal = params.get("goal").and_then(|v| v.as_str()).map(|s| s.to_string());
                let allow_mut = params.get("allow_mutating").and_then(|v| v.as_bool()).unwrap_or(false);
                let resume = params.get("resume").and_then(|v| v.as_str()).map(|s| s.to_string());
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                exec_route(&pack, input, goal, allow_mut, None, resume, verbose)
            }
            "replay" => {
                let sid = params.get("session_id").and_then(|v| v.as_str()).unwrap_or("");
                let pack = params.get("pack").and_then(|v| v.as_str()).unwrap_or("replayed");
                let store = JsonlSessionStore::open(sid).map_err(|e| anyhow!(e))?;
                let events = store.load_all().map_err(|e| anyhow!(e))?;
                Ok(json!({"session_id": sid, "replayed": true, "events": events.len(), "result": replay_router(pack, &events)}))
            }
            "run" => {
                let pack = PathBuf::from(params.get("pack").and_then(|v| v.as_str()).unwrap_or(""));
                let input = params.get("input").and_then(|v| v.as_str()).unwrap_or("");
                let verbose = params.get("verbose").and_then(|v| v.as_bool()).unwrap_or(false);
                exec_run(&pack, input, None, verbose)
            }
            other => Err(anyhow!("unknown method '{other}'")),
        };

        let resp = match result {
            Ok(val) => json!({"jsonrpc": "2.0", "id": id, "result": val}),
            Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": e.to_string()}}),
        };
        writeln!(stdout, "{resp}")?;
        stdout.flush()?;
    }
    Ok(())
}

fn build_schema() -> Value {
    json!({
        "delegate_envelope": {
            "protocol": DELEGATE_PROTOCOL,
            "fields": ["protocol", "mode", "input_id", "lane1_evidence", "lane2_attestations", "resolved"],
            "forbidden": ["scratchpad", "probabilities", "scores", "trace"],
        },
        "pack_types": ["CascadePack", "RouterPack", "DomainPackSpec"],
        "formats": ["toml", "json"],
        "tool_kinds": ["tool", "self_recurse", "coding_agent", "frontier_llm", "stop", "escalate_human"],
        "tool_transports": ["subprocess", "bash", "mcp", "acp", "a2a"],
        "mcp_modes": ["auto", "stateless (2026-07-28)", "legacy (2025-11-25)"],
        "defaults": {
            "decision_model": "gemini-decision-2",
            "frontier_model": "gemini-4-helium",
            "thinking_level": "low",
            "slice_min_chars": 16000,
            "slice_neighbor_window": 1,
            "allow_mutating": false
        }
    })
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Decide {
            input,
            question,
            options,
            model,
            session,
            json: as_json,
        } => {
            let opts: BTreeMap<String, String> =
                serde_json::from_str(&options).context("parsing --options JSON")?;
            let out = exec_decide(&input, &question, opts, &model, session)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
        }
        Cmd::Cascade {
            pack,
            input,
            session,
            verbose,
        } => {
            let out = exec_cascade(&pack, &input, session, verbose)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Route {
            pack,
            input,
            goal,
            allow_mutating,
            session,
            resume,
            verbose,
        } => {
            let out = exec_route(&pack, &input, goal, allow_mutating, session, resume, verbose)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Replay { session_id, pack } => {
            let store = JsonlSessionStore::open(&session_id).map_err(|e| anyhow!(e))?;
            let events = store.load_all().map_err(|e| anyhow!(e))?;
            let res = replay_router(&pack, &events);
            println!("{}", serde_json::to_string_pretty(&json!({"session_id": session_id, "replayed": true, "events": events.len(), "result": res}))?);
        }
        Cmd::Mcp { sub } => match sub {
            McpCmd::List { cmd, url, mode, auth_env } => {
                let res = list_mcp_tools(&cmd, url.as_deref(), &mode, auth_env.as_deref())
                    .map_err(|e| anyhow!(e))?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },
        Cmd::A2a { sub } => match sub {
            A2aCmd::Card { url, auth_env } => {
                let res = fetch_agent_card(&url, auth_env.as_deref()).map_err(|e| anyhow!(e))?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },
        Cmd::Run {
            pack,
            input,
            session,
            verbose,
        } => {
            let out = exec_run(&pack, &input, session, verbose)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Serve => serve_stdio()?,
        Cmd::Sessions { sub } => match sub {
            SessionsCmd::List { json: as_json } => {
                let rows: Vec<Value> = JsonlSessionStore::list_sessions()
                    .into_iter()
                    .map(|(id, p, n)| json!({"session_id": id, "events": n, "path": p.display().to_string()}))
                    .collect();
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else if rows.is_empty() {
                    println!("No saved sessions.");
                } else {
                    for r in rows {
                        println!(
                            "{}\t{} events\t{}",
                            r["session_id"].as_str().unwrap_or(""),
                            r["events"],
                            r["path"].as_str().unwrap_or("")
                        );
                    }
                }
            }
            SessionsCmd::Show { id } => {
                let store = JsonlSessionStore::open(&id).map_err(|e| anyhow!(e))?;
                let events = store.load_all().map_err(|e| anyhow!(e))?;
                println!("{}", serde_json::to_string_pretty(&events)?);
            }
        },
        Cmd::Status { json: _ } => {
            println!("{}", serde_json::to_string_pretty(&build_status())?);
        }
        Cmd::Doctor { live, json: _ } => {
            let status = build_status();
            let dir = JsonlSessionStore::default_root();
            let dir_ok = fs::create_dir_all(&dir).is_ok();
            let mut checks = vec![
                json!({"check": "gemini_api_key", "ok": status["gemini_api_key_set"]}),
                json!({"check": "sessions_dir_writable", "ok": dir_ok, "path": dir.display().to_string()}),
            ];
            if live {
                let live_ok = match GeminiProvider::from_env() {
                    Ok(p) => {
                        let mut q = BTreeMap::new();
                        q.insert("ping".into(), DecisionQuestion::Noul { instructions: "Is 'yes' present?".into() });
                        p.decide(&DecisionRequest {
                            model: "gemini-decision-2".into(),
                            input: "yes".into(),
                            questions: q,
                        })
                        .is_ok()
                    }
                    Err(_) => false,
                };
                checks.push(json!({"check": "live_decisions_api", "ok": live_ok}));
            }
            let all_ok = checks.iter().all(|c| c["ok"].as_bool() == Some(true));
            println!("{}", serde_json::to_string_pretty(&json!({"ok": all_ok, "checks": checks}))?);
            if !all_ok {
                std::process::exit(1);
            }
        }
        Cmd::Schema => {
            println!("{}", serde_json::to_string_pretty(&build_schema())?);
        }
    }
    Ok(())
}
