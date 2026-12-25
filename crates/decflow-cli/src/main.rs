mod config_cli;
mod dataset;
mod eval_cli;
mod draft_cli;
mod filter_cli;
mod human_cli;
mod links;
mod sharpen_cli;
mod teach_cli;
mod work;
mod refine_cli;
mod inline_ui;
mod serve;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use decflow_core::{
    binary_normalized_entropy, normalized_entropy, pack_schema, parse_node_pack, parse_pack,
    replay_router, replay_router_with_hooks, resolve_config, round4, run_cascade, run_dag, run_domain_pack, run_router_ctx,
    top_margin, A2aPeerRef, AcpHarnessRef, AxisSpec, ConfigOverrides, DecisionAnswer,
    DecisionProvider, DecisionQuestion, DecisionRequest, HookBackend, HookChain, HookPolicyPack, HookSpec,
    McpServerRef, NodeLoader, NodeRef, ProvenanceLedger, ProviderError, RuntimeContext,
    SessionRecorder, SessionStore, Telemetry, DELEGATE_PROTOCOL, HOOK_PROTOCOL, UNABLE_TO_DETERMINE,
};
use decflow_providers::{
    fetch_agent_card, list_mcp_tools, load_guard, CompositeExecutor, CompositeHookHandler, ConfigStore,
    GeminiProvider, HostRpcCallback, JsonlSessionStore, MultiFrontierProvider, VcrMode,
    VcrProvider,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const HELP: &str = "Examples:
  decflow \"which of these need an answer today?\" mail/*.txt
  git diff | decflow is \"changes how people log in\" && echo needs review
  decflow is \"asks for a refund\" --lines tickets.txt
  decflow pick \"what is this?\" invoice,receipt,letter scans/*.png
  decflow draft \"who should answer, and how urgent is it?\" > triage.toml
  decflow tag triage.toml --lines tickets.jsonl > labelled.jsonl

More commands, each with its own --help:
  packs      cascade, dag, route, run, init, refine, calibrate, decide
  sessions   sessions, replay
  tools      mcp, a2a, acp, serve
  settings   config, profile, status";

#[derive(Parser)]
#[command(
    name = "decflow",
    version,
    about = "Ask a question about any text, PDF, picture, call or video. Get a label back, not an essay.",
    after_help = HELP
)]
struct Cli {
    /// Named profile override (e.g. ~/.decflow/profiles/<name>.toml).
    #[arg(long, global = true)]
    profile: Option<String>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Say what you want. A decision picks the way: is, tag with a saved or a new pack, ask, or tools and agents.
    Do {
        request: String,
        #[command(flatten)]
        items: filter_cli::Items,
        #[command(flatten)]
        limits: work::Limits,
    },
    /// Yes or no? With files or --lines, prints the ones that are yes.
    Is {
        question: String,
        /// Print the ones that are not a yes.
        #[arg(long, short = 'v')]
        not: bool,
        #[command(flatten)]
        items: filter_cli::Items,
    },
    /// Which of these labels? With files or --lines, prints the label, a tab and the item.
    Pick {
        question: String,
        /// Comma-separated: `bug,feature`, or with meanings: `bug=something is broken,feature=a new wish`.
        labels: String,
        #[command(flatten)]
        items: filter_cli::Items,
    },
    /// Turn a request in plain words into a pack for `tag`. A large model writes it, once.
    Draft {
        request: String,
        /// A few typical items, so that the questions fit them.
        samples: Vec<PathBuf>,
    },
    /// Add a pack's answers to every item, as JSON lines. An item that fails is reported on stderr and left out.
    Tag {
        /// A cascade or dag pack.
        pack: PathBuf,
        #[command(flatten)]
        items: filter_cli::Items,
    },
    /// Find what a pack's questions leave open. Prints a better pack.
    ///
    /// Needs typical items but no labels. A large model writes other versions of each question. Where their
    /// answers disagree, the question is ambiguous, and you are asked about the one item that divides them most.
    Sharpen(sharpen_cli::SharpenArgs),
    /// Correct a pack: `teach PACK ITEM key=label`. Then `teach PACK` rewrites its questions, if that is clearly better.
    ///
    /// Teach some items that it got right, too. Half of the examples are kept back to test the new questions.
    Teach {
        pack: PathBuf,
        /// A text, a text file or a link.
        item: Option<String>,
        /// The right answers, as key=label.
        answers: Vec<String>,
    },
    /// Manage layered configuration (~/.decflow/settings.json, .decflow.toml, env, flags).
    #[command(hide = true)]
    Config {
        #[command(subcommand)]
        sub: ConfigCmd,
    },
    /// Manage reusable named profiles under ~/.decflow/profiles/.
    #[command(hide = true)]
    Profile {
        #[command(subcommand)]
        sub: ProfileCmd,
    },
    /// Manage reusable target ACP coding harnesses (fx acp, gemini --acp, claude-agent-acp, ...).
    #[command(hide = true)]
    Acp {
        #[command(subcommand)]
        sub: AcpCmd,
    },
    /// Send a prompt to a large model and print what it writes.
    Ask {
        prompt: String,
        #[arg(long = "input", short = 'i')]
        inputs: Vec<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        auth_env: Option<String>,
        #[arg(long)]
        thinking_level: Option<String>,
        #[command(flatten)]
        vcr: Vcr,
        #[arg(long)]
        json: bool,
    },
    /// Interactive shell, to try packs and change settings.
    Chat {
        #[arg(long)]
        pack: Option<PathBuf>,
        #[arg(long)]
        hooks: Option<PathBuf>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long)]
        auth_env: Option<String>,
        #[arg(long)]
        allow_mutating: bool,
        #[arg(long)]
        session: Option<String>,
    },
    /// Scaffold starter TOML templates (`adk`, `acp`, `llm`, `hooks`, `dag`).
    #[command(hide = true)]
    Init {
        template: String,
        #[arg(long, short = 'o')]
        out: Option<PathBuf>,
    },
    /// One-shot closed-set decision returning calibrated conf, margin, norm_entropy, and cost.
    #[command(hide = true)]
    Decide {
        #[arg(long = "input", short = 'i')]
        inputs: Vec<String>,
        #[arg(long)]
        question: String,
        #[arg(long)]
        options: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        session: Option<String>,
        #[command(flatten)]
        vcr: Vcr,
        #[arg(long)]
        json: bool,
    },
    /// Run a declarative CascadePack (TOML/JSON) with 1 batched fast call + optional sliced frontier call.
    #[command(hide = true)]
    Cascade(StaticArgs),
    /// Run a static compiled DagPack (TOML/JSON) with conditional branching and zero router overhead.
    #[command(hide = true)]
    Dag(StaticArgs),
    /// Run a declarative RouterPack (TOML/JSON) with dynamic hooks, slots, parallel waves, multi-LLM, and resume.
    #[command(hide = true)]
    Route(RouteArgs),
    /// Zero-network replay (or shadow-mode `--hooks` policy simulation) over a saved session log.
    #[command(hide = true)]
    Replay {
        session_id: String,
        #[arg(long, default_value = "replayed")]
        pack: String,
        #[arg(long)]
        hooks: Option<PathBuf>,
    },
    /// Score a pack against labelled examples.
    Eval(eval_cli::EvalArgs),
    /// Repair the questions a cascade pack gets wrong, using labelled data. The large model
    /// proposes changes from half of the documents. A change is kept only if it makes clearly
    /// fewer mistakes on the other half. Writes a new pack for you to review.
    #[command(hide = true)]
    Refine(refine_cli::RefineArgs),
    /// Sweep binary thresholds on scored JSONL data to compute risk-coverage & EV gate thresholds.
    #[command(hide = true)]
    Calibrate {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 40)]
        steps: usize,
    },
    /// Inspect, register, and manage local stdio or remote Streamable HTTP MCP servers.
    #[command(hide = true)]
    Mcp {
        #[command(subcommand)]
        sub: McpCmd,
    },
    /// Inspect, register, and manage remote Agent2Agent (A2A v1.0 / ADK) peers.
    #[command(hide = true)]
    A2a {
        #[command(subcommand)]
        sub: A2aCmd,
    },
    /// Run a declarative recursive DomainPackSpec (TOML/JSON) with schema expansion & VoI gating.
    #[command(hide = true)]
    Run {
        #[command(flatten)]
        input: PackInput,
        #[arg(long)]
        session: Option<String>,
        #[arg(long)]
        verbose: bool,
    },
    /// Run as a stdio JSON-RPC 2.0 server with bidirectional `decflow/hook` and `config/*` RPCs.
    #[command(hide = true)]
    Serve {
        #[arg(long)]
        hooks: Option<PathBuf>,
        #[command(flatten)]
        vcr: Vcr,
    },
    /// Inspect durable append-only sessions under ~/.decflow/sessions/.
    #[command(hide = true)]
    Sessions {
        #[command(subcommand)]
        sub: SessionsCmd,
    },
    /// Fast zero-network runtime status probe.
    #[command(hide = true)]
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Check keys and settings; --live also calls the model.
    Doctor {
        #[arg(long)]
        live: bool,
        #[arg(long)]
        json: bool,
    },
    /// Find mistakes in a pack, and in the packs its tools and hooks call, without calling a model.
    Check {
        #[arg(long)]
        pack: PathBuf,
    },
    /// Print the JSON Schema of a pack kind, or of the wire formats.
    Schema {
        #[arg(value_parser = ["cascade", "dag", "router", "domain"])]
        pack: Option<String>,
    },
}

#[derive(Args, Clone, Default)]
struct PackInput {
    #[arg(long)]
    pack: PathBuf,
    #[arg(long = "input", short = 'i')]
    inputs: Vec<String>,
    #[arg(long = "attest")]
    attest: Vec<String>,
}

#[derive(Args, Default)]
struct Frontier {
    #[arg(long)]
    frontier_model: Option<String>,
    #[arg(long)]
    frontier_provider: Option<String>,
    #[arg(long)]
    frontier_url: Option<String>,
    #[arg(long)]
    frontier_auth_env: Option<String>,
}

impl Frontier {
    /// Replace what the pack says with whatever was given.
    fn apply(&self, model: &mut String, provider: &mut Option<String>, url: &mut Option<String>, auth_env: &mut Option<String>) {
        if let Some(m) = &self.frontier_model { model.clone_from(m); }
        if self.frontier_provider.is_some() { provider.clone_from(&self.frontier_provider); }
        if self.frontier_url.is_some() { url.clone_from(&self.frontier_url); }
        if self.frontier_auth_env.is_some() { auth_env.clone_from(&self.frontier_auth_env); }
    }

    fn provider(&self) -> MultiFrontierProvider {
        MultiFrontierProvider::from_env().with_defaults(
            self.frontier_provider.clone(),
            self.frontier_url.clone(),
            self.frontier_auth_env.clone(),
        )
    }
}

#[derive(Args, Clone, Default)]
struct Vcr {
    #[arg(long, default_value = "off", value_parser = ["off", "read", "record", "auto"])]
    vcr: String,
    #[arg(long)]
    vcr_dir: Option<PathBuf>,
}

impl Vcr {
    fn wrap<P>(&self, inner: P) -> VcrProvider<P> {
        open_vcr(inner, &self.vcr, &self.vcr_dir)
    }
}

fn open_vcr<P>(inner: P, mode: &str, dir: &Option<PathBuf>) -> VcrProvider<P> {
    let dir = dir.clone().unwrap_or_else(VcrProvider::<GeminiProvider>::default_dir);
    VcrProvider::new(inner, dir, VcrMode::parse(mode))
}

#[derive(Args)]
struct StaticArgs {
    #[command(flatten)]
    input: PackInput,
    #[command(flatten)]
    frontier: Frontier,
    #[arg(long)]
    session: Option<String>,
    #[command(flatten)]
    vcr: Vcr,
    #[arg(long)]
    progress: bool,
    #[arg(long)]
    verbose: bool,
}

#[derive(Args, Default)]
struct RouteArgs {
    #[command(flatten)]
    input: PackInput,
    #[arg(long)]
    goal: Option<String>,
    #[command(flatten)]
    frontier: Frontier,
    #[arg(long)]
    decision_model: Option<String>,
    #[arg(long)]
    allow_mutating: bool,
    #[arg(long)]
    hooks: Option<PathBuf>,
    #[arg(long)]
    session: Option<String>,
    #[arg(long)]
    resume: Option<String>,
    #[command(flatten)]
    vcr: Vcr,
    #[arg(long)]
    progress: bool,
    #[arg(long)]
    verbose: bool,
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// Show resolved layered configuration and source layer for each key.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Get one resolved configuration value.
    Get { key: String },
    /// Persist a configuration value in ~/.decflow/settings.json (global or per-workspace).
    Set {
        key: String,
        value: String,
        #[arg(long)]
        workspace: bool,
    },
    /// Print config directory and file paths.
    Path,
    /// Trust (or --revoke) the current workspace's committed `.decflow.toml`.
    Trust {
        #[arg(long)]
        revoke: bool,
    },
}

#[derive(Subcommand)]
enum ProfileCmd {
    List {
        #[arg(long)]
        json: bool,
    },
    Save { name: String },
    Show { name: String },
}

#[derive(Subcommand)]
enum AcpCmd {
    List {
        #[arg(long)]
        json: bool,
    },
    /// `decflow acp add claude` finds the command by itself. So do agy, codex, gemini and every other
    /// agent on https://agentclientprotocol.com. For your own, give --name and --cmd.
    Add {
        agent: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        cmd: Vec<String>,
        #[arg(long)]
        cwd: Option<String>,
        #[arg(long)]
        hooks: Option<String>,
        #[arg(long, default_value = "")]
        description: String,
    },
    Remove { name: String },
}

#[derive(Subcommand)]
enum McpCmd {
    /// Call `tools/list` on an MCP server (stdio via --cmd or HTTP via --url), or list registered servers if omitted.
    List {
        #[arg(long)]
        cmd: Vec<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long)]
        auth_env: Option<String>,
    },
    /// Register an MCP server in ~/.decflow/mcp.toml (never stores plaintext secrets).
    Add {
        #[arg(long)]
        name: String,
        #[arg(long)]
        cmd: Vec<String>,
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long)]
        auth_env: Option<String>,
        #[arg(long = "tool")]
        tools: Vec<String>,
        #[arg(long = "idempotent")]
        idempotent_tools: Vec<String>,
        #[arg(long, default_value = "")]
        description: String,
    },
    Remove { name: String },
}

#[derive(Subcommand)]
enum A2aCmd {
    Card {
        url: String,
        #[arg(long)]
        auth_env: Option<String>,
    },
    List {
        #[arg(long)]
        json: bool,
    },
    Add {
        #[arg(long)]
        name: String,
        #[arg(long)]
        url: String,
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long)]
        context_id: Option<String>,
        #[arg(long)]
        auth_env: Option<String>,
        #[arg(long, default_value = "")]
        description: String,
    },
    Remove { name: String },
}

#[derive(Subcommand)]
enum SessionsCmd {
    List {
        #[arg(long)]
        json: bool,
    },
    Show { id: String },
}

struct FsNodeLoader {
    base_dir: PathBuf,
}

impl NodeLoader for FsNodeLoader {
    fn load_node(&self, rel: &str) -> Result<NodeRef, ProviderError> {
        load_pack(&self.base_dir.join(rel)).map_err(|e| ProviderError::Tool("node_loader".into(), format!("{e:#}")))
    }
}

fn read_file<T>(path: &Path, parse: fn(&str, &str) -> Result<T, String>) -> Result<T> {
    let raw = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("toml");
    parse(&raw, ext).map_err(|e| anyhow!("{}: {e}", path.display()))
}

fn load_pack(path: &Path) -> Result<NodeRef> {
    read_file(path, parse_node_pack)
}

fn load_hooks_file(path: &Path) -> Result<Vec<HookSpec>> {
    Ok(read_file::<HookPolicyPack>(path, parse_pack)?.hooks)
}

fn make_ledger(input: &PackInput) -> Result<(String, ProvenanceLedger)> {
    let (id, items) = human_cli::load_inputs(&input.inputs)?;
    let mut ledger = ProvenanceLedger::new();
    for item in items {
        ledger.add_evidence(item);
    }
    for (k, v) in human_cli::parse_attestations(&input.attest)? {
        ledger.commit_attestation(k, v);
    }
    Ok((id, ledger))
}

/// Append one event to the session, starting a new one if none is named. Returns its id.
fn log_session(session: Option<String>, kind: &str, payload: Value) -> String {
    let sid = session.unwrap_or_else(JsonlSessionStore::new_session_id);
    if let Ok(mut store) = JsonlSessionStore::open(&sid) {
        if let Ok(mut rec) = SessionRecorder::new(&sid, &mut store) {
            let _ = rec.emit(kind, payload);
        }
    }
    sid
}

fn exec_decide(
    inputs: Vec<String>,
    question: &str,
    options: BTreeMap<String, String>,
    model: &str,
    session: Option<String>,
    vcr: &Vcr,
) -> Result<Value> {
    let (id, ledger) = make_ledger(&PackInput { inputs, ..Default::default() })?;
    let source = ledger.evidence().first().map(|e| e.source.clone()).unwrap_or_else(|| "input".into());
    let text = ledger.render_input();
    let provider = vcr.wrap(GeminiProvider::from_env().map_err(|e| anyhow!(e))?);
    let question = DecisionQuestion::Choice {
        instructions: question.to_string(),
        criteria: options.into_iter().collect(),
    };
    let res = provider
        .decide(&DecisionRequest {
            model: model.to_string(),
            input: text,
            questions: BTreeMap::from([("decision".to_string(), question)]),
        })
        .map_err(|e| anyhow!(e))?;

    let mut telemetry = Telemetry::default();
    telemetry.record_decision(model, &res.usage);

    let Some(DecisionAnswer::Choice { choice, confidence: conf, probabilities: probs }) = res.answers.get("decision") else {
        bail!("provider returned unexpected answer type");
    };
    let (_, margin) = top_margin(probs);
    let ne = if probs.is_empty() { binary_normalized_entropy(*conf) } else { normalized_entropy(probs) };

    let sid = log_session(session, "decide", json!({
        "id": id, "source": source, "choice": choice, "conf": conf,
        "margin": margin, "norm_entropy": ne, "telemetry": telemetry.rounded(),
    }));

    Ok(json!({
        "session_id": sid, "id": id, "model": model, "choice": choice,
        "conf": round4(*conf), "margin": round4(margin), "norm_entropy": round4(ne),
        "probabilities": probs, "telemetry": telemetry.rounded(),
    }))
}

/// Run a cascade or DAG pack, whichever `kind` names.
fn exec_static(kind: &str, args: StaticArgs) -> Result<Value> {
    let mut node = load_pack(&args.input.pack)?;
    let (cfg, size) = match &mut node {
        NodeRef::Cascade(p) if kind == "cascade" => (&mut p.config, format!("{} checks", p.checks.len())),
        NodeRef::Dag(p) if kind == "dag" => (&mut p.config, format!("{} nodes", p.nodes.len())),
        _ => bail!("{} is not a {kind} pack", args.input.pack.display()),
    };
    args.frontier.apply(&mut cfg.frontier_model, &mut cfg.frontier_provider, &mut cfg.frontier_url, &mut cfg.frontier_auth_env);
    let (id, mut ledger) = make_ledger(&args.input)?;
    if args.progress {
        eprintln!("{kind} {} ({size})...", node.name());
    }
    let provider = args.vcr.wrap(args.frontier.provider());
    let (result, event) = match &node {
        NodeRef::Dag(pack) => {
            let res = run_dag(pack, &mut ledger, &provider, &provider).map_err(|e| anyhow!(e))?;
            let event = json!({"id": id, "pack": pack.name, "waves": res.waves, "skipped": res.skipped, "unresolved": res.unresolved, "blocked": res.blocked, "telemetry": res.telemetry});
            (json!(res), event)
        }
        _ => {
            let NodeRef::Cascade(pack) = &node else { unreachable!("checked above") };
            let mut res = run_cascade(pack, &mut ledger, &provider, &provider).map_err(|e| anyhow!(e))?;
            if !args.verbose { res.trace.clear(); }
            let event = json!({"id": id, "pack": pack.name, "telemetry": res.telemetry, "flagged": res.flagged_checks, "unresolved": res.unresolved_checks});
            (json!(res), event)
        }
    };
    let sid = log_session(args.session, kind, event);
    let mut out = json!({"session_id": sid, "id": id, "result": result});
    // A cascade result carries its own trace.
    if args.verbose && kind == "dag" {
        out["trace"] = serde_json::to_value(ledger.trace()).unwrap_or(Value::Null);
    }
    Ok(out)
}

fn exec_route(args: RouteArgs, extra_hooks: Vec<HookSpec>, host_rpc: Option<HostRpcCallback>) -> Result<Value> {
    let pack_path = &args.input.pack;
    let NodeRef::Router(mut pack) = load_pack(pack_path)? else { bail!("{} is not a router pack", pack_path.display()) };
    if let Some(g) = args.goal.clone() { pack.goal = g; }
    args.frontier.apply(&mut pack.frontier_model, &mut pack.frontier_provider, &mut pack.frontier_url, &mut pack.frontier_auth_env);
    if let Some(dm) = args.decision_model.clone() { pack.decision_model = dm; }
    if args.allow_mutating { pack.allow_mutating = true; }
    let hook_chain = HookChain::new([pack.hooks.clone(), extra_hooks].concat());

    let base_dir = pack_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
    let (id, mut ledger) = make_ledger(&args.input)?;
    if args.progress {
        eprintln!(
            "route {} ({} tools, {} hooks, frontier={})...",
            pack.name, pack.tools.len(), hook_chain.hooks().len(), pack.frontier_model
        );
    }

    let inner = args.frontier.provider();
    let provider = args.vcr.wrap(inner.clone());
    let exec = CompositeExecutor::new();
    let mut hook_handler = CompositeHookHandler::new()
        .with_base_dir(&base_dir)
        .with_multi_provider(Arc::new(inner));
    if let Some(cb) = host_rpc {
        hook_handler = hook_handler.with_host_rpc(cb);
    }
    let loader = FsNodeLoader { base_dir };

    let resuming = args.resume.is_some();
    let sid = args.resume.or(args.session).unwrap_or_else(JsonlSessionStore::new_session_id);
    let mut store = JsonlSessionStore::open(&sid).map_err(|e| anyhow!(e))?;
    let resume_events = if resuming { store.load_all().map_err(|e| anyhow!(e))? } else { Vec::new() };
    let mut rec = SessionRecorder::new(&sid, &mut store).map_err(|e| anyhow!(e))?;
    if !args.input.attest.is_empty() {
        let _ = rec.emit("human_attestation", json!({"attestations": ledger.attestations()}));
    }

    let mut ctx = RuntimeContext {
        decision: &provider,
        frontier: &provider,
        executor: &exec,
        hooks: &hook_chain,
        hook_handler: &hook_handler,
        node_loader: &loader,
        recorder: Some(&mut rec),
        session_id: sid.clone(),
        depth: 0,
        active_packs: BTreeSet::from([pack.name.clone()]),
    };

    let res = run_router_ctx(&pack, &id, &mut ledger, &resume_events, &mut ctx).map_err(|e| anyhow!(e))?;
    let mut out = json!({"session_id": sid, "resumed_events": resume_events.len(), "id": id, "result": res});
    if args.verbose {
        out["trace"] = serde_json::to_value(ledger.trace()).unwrap_or(Value::Null);
    }
    Ok(out)
}

fn exec_run(input: PackInput, session: Option<String>, verbose: bool) -> Result<Value> {
    let NodeRef::Domain(pack) = load_pack(&input.pack)? else { bail!("{} is not a domain pack", input.pack.display()) };
    let (id, ledger) = make_ledger(&input)?;
    if ledger.has_images() {
        return Err(anyhow!("domain packs read text only; use a cascade or router pack for pictures"));
    }
    let text = ledger.render_for_model();
    let provider = GeminiProvider::from_env().map_err(|e| anyhow!(e))?;
    let attest_map = ledger.attestations().clone();
    let oracle = |ax: &AxisSpec| attest_map.get(&ax.id).cloned().unwrap_or_else(|| UNABLE_TO_DETERMINE.to_string());
    let mut res = run_domain_pack(&pack, &id, &text, &provider, &oracle).map_err(|e| anyhow!(e))?;
    if !verbose { res.trace.clear(); }
    let sid = log_session(session, "run", json!({"id": id, "pack": pack.name, "emitted_codes": res.emitted_codes, "telemetry": res.telemetry}));
    Ok(json!({"session_id": sid, "id": id, "result": res}))
}

fn exec_replay(session_id: &str, pack: &str, hooks: Option<&Path>) -> Result<Value> {
    let store = JsonlSessionStore::open(session_id).map_err(|e| anyhow!(e))?;
    let events = store.load_all().map_err(|e| anyhow!(e))?;
    let Some(path) = hooks else {
        return Ok(json!({"session_id": session_id, "replayed": true, "events": events.len(), "result": replay_router(pack, &events)}));
    };
    let chain = HookChain::new(load_hooks_file(path)?);
    let handler = CompositeHookHandler::new().with_base_dir(path.parent().unwrap_or_else(|| Path::new(".")));
    let report = replay_router_with_hooks(pack, &events, &chain, &handler);
    Ok(json!({"session_id": session_id, "replayed": true, "shadow": true, "report": report}))
}

fn build_status() -> Value {
    let key_set = env::var("GEMINI_API_KEY").or_else(|_| env::var("GOOGLE_API_KEY")).map(|v| !v.trim().is_empty()).unwrap_or(false);
    let sessions_dir = JsonlSessionStore::default_root();
    let sessions_count = JsonlSessionStore::list_sessions().len();
    let cfg_store = ConfigStore::default_open();
    let mcp_count = cfg_store.load_mcp().map(|m| m.servers.len()).unwrap_or(0);
    let ag = cfg_store.load_agents().unwrap_or_default();
    // Status still answers when a config file is broken.
    let defaults = ConfigOverrides::default();
    let res = config_cli::load_resolved(&defaults)
        .map(|(_, _, res)| res)
        .unwrap_or_else(|_| resolve_config(".", &defaults, &defaults, &Default::default(), None));
    json!({
        "name": "decflow",
        "version": env!("CARGO_PKG_VERSION"),
        "protocol": DELEGATE_PROTOCOL,
        "hook_protocol": HOOK_PROTOCOL,
        "config_home": cfg_store.root().display().to_string(),
        "workspace_trusted": res.workspace_trusted,
        "resolved_frontier": format!("{}/{}", res.frontier_provider.value, res.frontier_model.value),
        "resolved_thinking_level": res.thinking_level.value,
        "registered_mcp_servers": mcp_count,
        "registered_a2a_peers": ag.a2a_peers.len(),
        "registered_acp_harnesses": ag.acp_harnesses.len(),
        "human_commands": ["ask", "chat", "init", "config", "profile"],
        "transports": ["subprocess", "bash", "mcp", "acp", "a2a"],
        "frontier_providers": ["gemini", "openai (incl. OpenRouter/vLLM/Ollama)", "anthropic"],
        "gemini_api_key_set": key_set,
        "openai_api_key_set": config_cli::env_set("OPENAI_API_KEY"),
        "anthropic_api_key_set": config_cli::env_set("ANTHROPIC_API_KEY"),
        "sessions_dir": sessions_dir.display().to_string(),
        "saved_sessions": sessions_count,
    })
}

fn build_schema() -> Value {
    json!({
        "delegate_envelope": {
            "protocol": DELEGATE_PROTOCOL,
            "fields": ["protocol", "mode", "input_id", "execution_id", "args", "lane1_evidence", "lane2_attestations", "resolved"],
            "forbidden": ["scratchpad", "probabilities", "scores", "trace"],
        },
        "hook_contract": {
            "protocol": HOOK_PROTOCOL,
            "events": ["pre_tool_call", "on_permission_request", "post_tool_call", "pre_stop", "on_step"],
            "backends": ["allow", "deny", "escalate_human", "command", "http", "host_rpc", "decision_pack"],
            "verdict_actions": ["allow", "deny", "escalate_human", "defer"],
            "fail_modes": ["deny (default)", "escalate_human", "defer"],
        },
        "config_precedence": ["flag", "env", "workspace (~/.decflow/settings.json)", "user (~/.decflow/settings.json)", "repo (.decflow.toml, trust-gated)", "builtin_default"],
        "slash_commands": ["/config", "/model", "/effort", "/mcp", "/a2a", "/acp", "/hooks", "/profile", "/doctor", "/file", "/attest", "/status", "/trace", "/help", "/quit"],
        "pack_types": ["CascadePack", "DagPack", "RouterPack", "DomainPackSpec", "HookPolicyPack"],
        "init_templates": ["adk", "acp", "llm", "hooks", "dag"],
        "tool_transports": ["subprocess", "bash", "mcp", "acp", "a2a"],
        "frontier_providers": ["gemini", "openai", "anthropic"],
        "a2a_modes": ["auto (v1.0 -> legacy v0.3)", "v1 (SendMessage)", "legacy (message/send)"],
        "mcp_modes": ["auto", "stateless (2026-07-28)", "legacy (2025-11-25)"],
        "serve_methods": ["initialize", "status", "schema", "config/resolve", "config/get", "config/set", "decide", "cascade", "dag", "route", "replay", "run"],
    })
}

/// Check a pack and every pack that its tools and hooks can reach.
fn exec_check(path: &Path) -> Result<Value> {
    let base = path.parent().unwrap_or(Path::new(""));
    let mut todo = vec![(path.to_path_buf(), Vec::new())];
    let mut packs = BTreeMap::new();
    while let Some((file, mut callers)) = todo.pop() {
        let node = load_pack(&file)?;
        packs.insert(file.clone(), node.kind_str());
        if callers.iter().any(|c| c == node.name()) {
            bail!("{}: pack '{}' ends up calling itself", file.display(), node.name());
        }
        callers.push(node.name().to_string());
        let NodeRef::Router(router) = node else { continue };
        for hook in router.hooks {
            if let HookBackend::DecisionPack { pack, pass_if_all, deny_if_any, escalate_if_any, .. } = hook.backend {
                let guard = base.join(pack);
                load_guard(&guard, &[pass_if_all, deny_if_any, escalate_if_any].concat())
                    .map_err(|e| anyhow!("{}: hook '{}': {e}", file.display(), hook.id))?;
                packs.insert(guard, "cascade");
            }
        }
        for tool in router.tools {
            if let Some(field) = tool.missing_field() {
                bail!("{}: tool '{}' needs `{field}`", file.display(), tool.id);
            }
            if let Some(called) = tool.called_pack() {
                if callers.len() > router.max_recurse_depth {
                    bail!("{}: tool '{}' goes deeper than max_recurse_depth", file.display(), tool.id);
                }
                todo.push((base.join(called), callers.clone()));
            }
        }
    }
    Ok(json!({"ok": true, "packs": packs}))
}

fn show(value: &impl serde::Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn main() -> Result<()> {
    let mut args: Vec<_> = env::args_os().collect();
    // `decflow "what I want" files` is short for `decflow do "what I want" files`.
    if args.get(1).is_some_and(|a| {
        let a = a.to_string_lossy();
        a.contains(' ') || links::is_link(&a)
    }) {
        args.insert(1, "do".into());
    }
    let cli = Cli::parse_from(args);
    let global_profile = cli.profile;

    let Some(cmd) = cli.cmd else {
        if inline_ui::is_interactive_tty() {
            let flags = ConfigOverrides { active_profile: global_profile, ..Default::default() };
            return human_cli::exec_chat(None, None, flags, None);
        }
        println!("decflow v{} — run on a TTY for the interactive shell, or pass a subcommand (`decflow --help`).", env!("CARGO_PKG_VERSION"));
        return Ok(());
    };

    match cmd {
        Cmd::Draft { request, samples } => draft_cli::run(&request, &samples, global_profile)?,
        Cmd::Do { request, items, limits } => draft_cli::run_request(request, items, limits, global_profile)?,
        Cmd::Is { question, not, items } => filter_cli::exit(filter_cli::Verb::Is(question, not), items, global_profile),
        Cmd::Pick { question, labels, items } => filter_cli::exit(filter_cli::Verb::Pick(question, labels), items, global_profile),
        Cmd::Sharpen(args) => sharpen_cli::run(args)?,
        Cmd::Teach { pack, item, answers } => teach_cli::run(pack, item, answers)?,
        Cmd::Tag { pack, items } => filter_cli::exit(filter_cli::Verb::Tag(pack), items, global_profile),
        Cmd::Config { sub } => {
            let (store, mut settings, res) = config_cli::load_resolved(&ConfigOverrides { active_profile: global_profile, ..Default::default() })?;
            let ws = config_cli::current_workspace();
            match sub {
                ConfigCmd::List { json: as_json } => {
                    if as_json { show(&res)?; }
                    else { config_cli::print_resolved_human(&res); }
                }
                ConfigCmd::Get { key } => {
                    show(&config_cli::get_config_value(&res, &key)?)?;
                }
                ConfigCmd::Set { key, value, workspace } => {
                    config_cli::apply_setting(&mut settings, &ws, workspace, &key, &value)?;
                    store.save_settings(&settings).map_err(|e| anyhow!(e))?;
                    println!("saved {key}={value} ({})", if workspace { format!("workspace:{ws}") } else { "global".into() });
                }
                ConfigCmd::Path => {
                    show(&json!({
                        "home": store.root().display().to_string(),
                        "settings": store.settings_path().display().to_string(),
                        "mcp": store.mcp_path().display().to_string(),
                        "agents": store.agents_path().display().to_string(),
                        "profiles": store.profiles_dir().display().to_string(),
                        "project_config": ConfigStore::project_config_path(Path::new(&ws)).display().to_string(),
                    }))?;
                }
                ConfigCmd::Trust { revoke } => config_cli::set_trust(&store, &mut settings, &ws, !revoke)?,
            }
        }
        Cmd::Profile { sub } => {
            let store = ConfigStore::default_open();
            match sub {
                ProfileCmd::List { json: as_json } => {
                    let list = store.list_profiles();
                    if as_json { show(&list)?; }
                    else if list.is_empty() { println!("No saved profiles."); }
                    else { for n in list { println!("{n}"); } }
                }
                ProfileCmd::Save { name } => {
                    config_cli::interactive_profile(&store, &format!("save {name}"))?;
                }
                ProfileCmd::Show { name } => {
                    print!("{}", store.load_profile(&name).map_err(|e| anyhow!(e))?);
                }
            }
        }
        Cmd::Acp { sub } => {
            let store = ConfigStore::default_open();
            let mut reg = store.load_agents().map_err(|e| anyhow!(e))?;
            match sub {
                AcpCmd::List { json: as_json } => {
                    if as_json { show(&reg.acp_harnesses)?; }
                    else if reg.acp_harnesses.is_empty() { println!("No ACP harnesses registered."); }
                    else { for a in &reg.acp_harnesses { println!("{}\t{:?}\thooks={:?}", a.name, a.cmd, a.hooks_file); } }
                }
                AcpCmd::Add { agent, name, mut cmd, cwd, hooks, mut description } => {
                    let name = name.or(agent.clone()).context("name an agent, for example: decflow acp add claude")?;
                    if let (Some(agent), true) = (&agent, cmd.is_empty()) {
                        cmd = work::find_agent(agent)?;
                    }
                    if cmd.is_empty() { return Err(anyhow!("--cmd is required")); }
                    if description.is_empty() {
                        description = format!("{name}, a coding agent in this folder. Reads, writes, fixes and runs programs and files, with its own tools, skills and connectors.");
                    }
                    reg.acp_harnesses.retain(|a| a.name != name);
                    reg.acp_harnesses.push(AcpHarnessRef { name: name.clone(), cmd, cwd, timeout_s: None, hooks_file: hooks, description });
                    store.save_agents(&reg).map_err(|e| anyhow!(e))?;
                    println!("saved {name} -> {}", store.agents_path().display());
                }
                AcpCmd::Remove { name } => {
                    reg.acp_harnesses.retain(|a| a.name != name);
                    store.save_agents(&reg).map_err(|e| anyhow!(e))?;
                    println!("removed ACP harness '{name}'");
                }
            }
        }
        Cmd::Ask { prompt, inputs, model, provider, url, auth_env, thinking_level, vcr, json: as_json } => {
            let flags = ConfigOverrides {
                active_profile: global_profile,
                frontier_model: model,
                frontier_provider: provider,
                frontier_url: url,
                frontier_auth_env: auth_env,
                thinking_level,
                ..Default::default()
            };
            let (_, _, res) = config_cli::load_resolved(&flags)?;
            human_cli::exec_ask(&prompt, &inputs, &res, &vcr, as_json)?;
        }
        Cmd::Chat { pack, hooks, model, provider, url, auth_env, allow_mutating, session } => {
            let flags = ConfigOverrides {
                active_profile: global_profile,
                frontier_model: model,
                frontier_provider: provider,
                frontier_url: url,
                frontier_auth_env: auth_env,
                allow_mutating: if allow_mutating { Some(true) } else { None },
                hooks_file: hooks.as_ref().map(|p| p.display().to_string()),
                ..Default::default()
            };
            human_cli::exec_chat(pack.as_deref(), hooks.as_deref(), flags, session)?;
        }
        Cmd::Init { template, out } => {
            human_cli::exec_init(&template, out.as_deref())?;
        }
        Cmd::Decide { inputs, question, options, model, session, vcr, json: _ } => {
            let (_, _, res) = config_cli::load_resolved(&ConfigOverrides { decision_model: model, active_profile: global_profile, ..Default::default() })?;
            let opts: BTreeMap<String, String> = serde_json::from_str(&options).context("parsing --options JSON")?;
            show(&exec_decide(inputs, &question, opts, &res.decision_model.value, session, &vcr)?)?;
        }
        Cmd::Cascade(args) => show(&exec_static("cascade", args)?)?,
        Cmd::Dag(args) => show(&exec_static("dag", args)?)?,
        Cmd::Route(mut args) => {
            let (_, _, res) = config_cli::load_resolved(&ConfigOverrides {
                active_profile: global_profile,
                allow_mutating: if args.allow_mutating { Some(true) } else { None },
                hooks_file: args.hooks.as_ref().map(|p| p.display().to_string()),
                ..Default::default()
            })?;
            let extra = match args.hooks.take().or_else(|| res.hooks_file.value.map(PathBuf::from)) {
                Some(p) => load_hooks_file(&p)?,
                None => vec![],
            };
            args.allow_mutating = res.allow_mutating.value;
            show(&exec_route(args, extra, None)?)?;
        }
        Cmd::Replay { session_id, pack, hooks } => show(&exec_replay(&session_id, &pack, hooks.as_deref())?)?,
        Cmd::Eval(args) => show(&eval_cli::exec_eval(args)?)?,
        Cmd::Refine(args) => show(&refine_cli::exec_refine(args)?)?,
        Cmd::Calibrate { dataset, steps } => {
            show(&eval_cli::exec_calibrate(&dataset, steps)?)?;
        }
        Cmd::Mcp { sub } => {
            let store = ConfigStore::default_open();
            match sub {
                McpCmd::List { cmd, url, mode, auth_env } => {
                    if cmd.is_empty() && url.is_none() {
                        let reg = store.load_mcp().map_err(|e| anyhow!(e))?;
                        show(&reg.servers)?;
                    } else {
                        let res = list_mcp_tools(&cmd, url.as_deref(), &mode, auth_env.as_deref()).map_err(|e| anyhow!(e))?;
                        show(&res)?;
                    }
                }
                McpCmd::Add { name, cmd, url, mode, auth_env, tools, idempotent_tools, description } => {
                    if cmd.is_empty() && url.is_none() { return Err(anyhow!("provide --url or --cmd")); }
                    let mut reg = store.load_mcp().map_err(|e| anyhow!(e))?;
                    reg.servers.retain(|s| s.name != name);
                    reg.servers.push(McpServerRef { name: name.clone(), cmd, url, mode, auth_env, tools, idempotent_tools, description });
                    store.save_mcp(&reg).map_err(|e| anyhow!(e))?;
                    println!("saved MCP server '{name}' -> {}", store.mcp_path().display());
                }
                McpCmd::Remove { name } => {
                    let mut reg = store.load_mcp().map_err(|e| anyhow!(e))?;
                    reg.servers.retain(|s| s.name != name);
                    store.save_mcp(&reg).map_err(|e| anyhow!(e))?;
                    println!("removed MCP server '{name}'");
                }
            }
        }
        Cmd::A2a { sub } => {
            let store = ConfigStore::default_open();
            match sub {
                A2aCmd::Card { url, auth_env } => {
                    show(&fetch_agent_card(&url, auth_env.as_deref()).map_err(|e| anyhow!(e))?)?;
                }
                A2aCmd::List { json: as_json } => {
                    let reg = store.load_agents().map_err(|e| anyhow!(e))?;
                    if as_json { show(&reg.a2a_peers)?; }
                    else if reg.a2a_peers.is_empty() { println!("No A2A peers registered."); }
                    else { for p in &reg.a2a_peers { println!("{}\t{}\t{}", p.name, p.mode, p.url); } }
                }
                A2aCmd::Add { name, url, mode, context_id, auth_env, description } => {
                    let mut reg = store.load_agents().map_err(|e| anyhow!(e))?;
                    reg.a2a_peers.retain(|p| p.name != name);
                    reg.a2a_peers.push(A2aPeerRef { name: name.clone(), url, mode, context_id, auth_env, description });
                    store.save_agents(&reg).map_err(|e| anyhow!(e))?;
                    println!("saved A2A peer '{name}' -> {}", store.agents_path().display());
                }
                A2aCmd::Remove { name } => {
                    let mut reg = store.load_agents().map_err(|e| anyhow!(e))?;
                    reg.a2a_peers.retain(|p| p.name != name);
                    store.save_agents(&reg).map_err(|e| anyhow!(e))?;
                    println!("removed A2A peer '{name}'");
                }
            }
        }
        Cmd::Run { input, session, verbose } => show(&exec_run(input, session, verbose)?)?,
        Cmd::Serve { hooks, vcr } => {
            let default_hooks = match hooks { Some(p) => load_hooks_file(&p)?, None => vec![] };
            serve::serve_stdio(default_hooks, vcr)?;
        }
        Cmd::Sessions { sub } => match sub {
            SessionsCmd::List { json: as_json } => {
                let rows: Vec<Value> = JsonlSessionStore::list_sessions().into_iter().map(|(id, p, n)| json!({"session_id": id, "events": n, "path": p.display().to_string()})).collect();
                if as_json { show(&rows)?; }
                else if rows.is_empty() { println!("No saved sessions."); }
                else { for r in rows { println!("{}\t{} events\t{}", r["session_id"].as_str().unwrap_or(""), r["events"], r["path"].as_str().unwrap_or("")); } }
            }
            SessionsCmd::Show { id } => {
                let store = JsonlSessionStore::open(&id).map_err(|e| anyhow!(e))?;
                show(&store.load_all().map_err(|e| anyhow!(e))?)?;
            }
        },
        Cmd::Status { json: _ } => show(&build_status())?,
        Cmd::Doctor { live, json: _ } => {
            let status = build_status();
            let dir = JsonlSessionStore::default_root();
            let dir_ok = fs::create_dir_all(&dir).is_ok();
            let (_, _, res) = config_cli::load_resolved(&ConfigOverrides::default())?;
            let mut checks = vec![
                json!({"check": "gemini_api_key", "ok": status["gemini_api_key_set"]}),
                json!({"check": "openai_api_key_optional", "ok": status["openai_api_key_set"]}),
                json!({"check": "anthropic_api_key_optional", "ok": status["anthropic_api_key_set"]}),
                json!({"check": "sessions_dir_writable", "ok": dir_ok, "path": dir.display().to_string()}),
                json!({"check": "config_warnings_optional", "ok": res.warnings.is_empty(), "warnings": res.warnings}),
            ];
            if live {
                let live_ok = match GeminiProvider::from_env() {
                    Ok(p) => {
                        let mut q = BTreeMap::new();
                        q.insert("ping".into(), DecisionQuestion::Noul { instructions: "Is 'yes' present?".into() });
                        p.decide(&DecisionRequest { model: "gemini-decision-2".into(), input: "yes".into(), questions: q }).is_ok()
                    }
                    Err(_) => false,
                };
                checks.push(json!({"check": "live_decisions_api", "ok": live_ok}));
            }
            let required_ok = checks.iter().filter(|c| !c["check"].as_str().unwrap_or("").ends_with("_optional")).all(|c| c["ok"].as_bool() == Some(true));
            show(&json!({"ok": required_ok, "checks": checks}))?;
            if !required_ok { std::process::exit(1); }
        }
        Cmd::Check { pack } => show(&exec_check(&pack)?)?,
        Cmd::Schema { pack: Some(kind) } => show(&pack_schema(&kind))?,
        Cmd::Schema { pack: None } => show(&build_schema())?,
    }
    Ok(())
}
