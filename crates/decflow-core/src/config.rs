use crate::spec::{RouterPack, ToolKind, ToolSpec, ToolTransport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Origin layer for a resolved configuration field (highest precedence wins, matching `fx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigSource {
    Flag,
    Env,
    WorkspaceOverride,
    UserProfile,
    RepoDefaults,
    BuiltinDefault,
}

impl ConfigSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            ConfigSource::Flag => "flag",
            ConfigSource::Env => "env",
            ConfigSource::WorkspaceOverride => "workspace",
            ConfigSource::UserProfile => "user",
            ConfigSource::RepoDefaults => "repo",
            ConfigSource::BuiltinDefault => "default",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourcedValue<T> {
    pub value: T,
    pub source: ConfigSource,
}

/// Reusable MCP server registration stored in `~/.decflow/mcp.toml` or `.decflow.toml`.
/// Secrets are never stored literally — only `auth_env` env var names.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct McpServerRef {
    pub name: String,
    #[serde(default)]
    pub cmd: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default = "default_auto")]
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_env: Option<String>,
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default)]
    pub idempotent_tools: Vec<String>,
    #[serde(default)]
    pub description: String,
}

/// Reusable A2A peer registration (e.g. Google ADK `to_a2a()`) stored in `~/.decflow/agents.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct A2aPeerRef {
    pub name: String,
    pub url: String,
    #[serde(default = "default_auto")]
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_env: Option<String>,
    #[serde(default)]
    pub description: String,
}

/// Reusable ACP coding harness registration (e.g. `fx acp`, `gemini --acp`, Claude Code).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcpHarnessRef {
    pub name: String,
    pub cmd: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_s: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks_file: Option<String>,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpRegistryFile {
    #[serde(default)]
    pub servers: Vec<McpServerRef>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentsRegistryFile {
    #[serde(default)]
    pub a2a_peers: Vec<A2aPeerRef>,
    #[serde(default)]
    pub acp_harnesses: Vec<AcpHarnessRef>,
}

/// Per-workspace user override stored inside `~/.decflow/settings.json -> workspaces[path]`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_auth_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_mutating: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pack: Option<String>,
}

/// Global user settings stored at `~/.decflow/settings.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecflowSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontier_auth_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_mutating: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_min_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_neighbor_window: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pack: Option<String>,
    #[serde(default)]
    pub trusted_workspaces: Vec<String>,
    #[serde(default)]
    pub workspaces: BTreeMap<String, WorkspaceSettings>,
}

/// Committed repository defaults (`<workspace>/.decflow.toml`).
///
/// Trust invariant (matching `fx`): a cloned repo CANNOT override `decision_model`,
/// `frontier_model`, or `frontier_provider`. Privileged fields (`allow_mutating`, `hooks_file`)
/// are ignored unless the workspace path is listed in `settings.trusted_workspaces`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProjectConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pack: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_mutating: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_min_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_neighbor_window: Option<usize>,
}

/// Optional high-precedence overrides supplied by CLI flags or environment variables.
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub active_profile: Option<String>,
    pub decision_model: Option<String>,
    pub frontier_provider: Option<String>,
    pub frontier_model: Option<String>,
    pub frontier_url: Option<String>,
    pub frontier_auth_env: Option<String>,
    pub thinking_level: Option<String>,
    pub allow_mutating: Option<bool>,
    pub hooks_file: Option<String>,
    pub default_pack: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedConfig {
    pub workspace: String,
    pub workspace_trusted: bool,
    pub active_profile: SourcedValue<Option<String>>,
    pub decision_model: SourcedValue<String>,
    pub frontier_provider: SourcedValue<String>,
    pub frontier_model: SourcedValue<String>,
    pub frontier_url: SourcedValue<Option<String>>,
    pub frontier_auth_env: SourcedValue<Option<String>>,
    pub thinking_level: SourcedValue<String>,
    pub allow_mutating: SourcedValue<bool>,
    pub slice_min_chars: SourcedValue<usize>,
    pub slice_neighbor_window: SourcedValue<usize>,
    pub hooks_file: SourcedValue<Option<String>>,
    pub default_pack: SourcedValue<Option<String>>,
    pub warnings: Vec<String>,
}

/// Pure 6-layer deterministic config resolver (`Flag > Env > Workspace > User > Repo > Default`).
pub fn resolve_config(
    workspace: &str,
    flags: &ConfigOverrides,
    env: &ConfigOverrides,
    user: &DecflowSettings,
    repo: Option<&ProjectConfig>,
) -> ResolvedConfig {
    let ws = user.workspaces.get(workspace);
    let trusted = user.trusted_workspaces.iter().any(|p| p == workspace);
    let mut warnings = Vec::new();

    let pick_str = |f: &Option<String>, e: &Option<String>, w: Option<&Option<String>>, u: &Option<String>, r: Option<&Option<String>>, def: &str| {
        if let Some(v) = f { return SourcedValue { value: v.clone(), source: ConfigSource::Flag }; }
        if let Some(v) = e { return SourcedValue { value: v.clone(), source: ConfigSource::Env }; }
        if let Some(Some(v)) = w { return SourcedValue { value: v.clone(), source: ConfigSource::WorkspaceOverride }; }
        if let Some(v) = u { return SourcedValue { value: v.clone(), source: ConfigSource::UserProfile }; }
        if let Some(Some(v)) = r { return SourcedValue { value: v.clone(), source: ConfigSource::RepoDefaults }; }
        SourcedValue { value: def.to_string(), source: ConfigSource::BuiltinDefault }
    };

    let pick_opt = |f: &Option<String>, e: &Option<String>, w: Option<&Option<String>>, u: &Option<String>, r: Option<&Option<String>>| {
        if let Some(v) = f { return SourcedValue { value: Some(v.clone()), source: ConfigSource::Flag }; }
        if let Some(v) = e { return SourcedValue { value: Some(v.clone()), source: ConfigSource::Env }; }
        if let Some(Some(v)) = w { return SourcedValue { value: Some(v.clone()), source: ConfigSource::WorkspaceOverride }; }
        if let Some(v) = u { return SourcedValue { value: Some(v.clone()), source: ConfigSource::UserProfile }; }
        if let Some(Some(v)) = r { return SourcedValue { value: Some(v.clone()), source: ConfigSource::RepoDefaults }; }
        SourcedValue { value: None, source: ConfigSource::BuiltinDefault }
    };

    // Repo privileged fields require explicit workspace trust.
    let repo_allow_mut = match repo.and_then(|r| r.allow_mutating) {
        Some(true) if !trusted => {
            warnings.push(format!(
                "ignored `.decflow.toml` allow_mutating=true because workspace '{workspace}' is untrusted (run `decflow config trust`)"
            ));
            None
        }
        other => other,
    };
    let repo_hooks = match repo.and_then(|r| r.hooks_file.as_ref()) {
        Some(h) if !trusted => {
            warnings.push(format!(
                "ignored `.decflow.toml` hooks_file='{h}' because workspace '{workspace}' is untrusted (run `decflow config trust`)"
            ));
            None
        }
        Some(h) => Some(h.clone()),
        None => None,
    };

    let allow_mutating = if let Some(v) = flags.allow_mutating {
        SourcedValue { value: v, source: ConfigSource::Flag }
    } else if let Some(v) = env.allow_mutating {
        SourcedValue { value: v, source: ConfigSource::Env }
    } else if let Some(v) = ws.and_then(|x| x.allow_mutating) {
        SourcedValue { value: v, source: ConfigSource::WorkspaceOverride }
    } else if let Some(v) = user.allow_mutating {
        SourcedValue { value: v, source: ConfigSource::UserProfile }
    } else if let Some(v) = repo_allow_mut {
        SourcedValue { value: v, source: ConfigSource::RepoDefaults }
    } else {
        SourcedValue { value: false, source: ConfigSource::BuiltinDefault }
    };

    let slice_min_chars = if let Some(v) = user.slice_min_chars {
        SourcedValue { value: v, source: ConfigSource::UserProfile }
    } else if let Some(v) = repo.and_then(|r| r.slice_min_chars) {
        SourcedValue { value: v, source: ConfigSource::RepoDefaults }
    } else {
        SourcedValue { value: 16_000, source: ConfigSource::BuiltinDefault }
    };

    let slice_neighbor_window = if let Some(v) = user.slice_neighbor_window {
        SourcedValue { value: v, source: ConfigSource::UserProfile }
    } else if let Some(v) = repo.and_then(|r| r.slice_neighbor_window) {
        SourcedValue { value: v, source: ConfigSource::RepoDefaults }
    } else {
        SourcedValue { value: 1, source: ConfigSource::BuiltinDefault }
    };

    ResolvedConfig {
        workspace: workspace.to_string(),
        workspace_trusted: trusted,
        active_profile: pick_opt(&flags.active_profile, &env.active_profile, ws.map(|x| &x.active_profile), &user.active_profile, None),
        decision_model: pick_str(&flags.decision_model, &env.decision_model, ws.map(|x| &x.decision_model), &user.decision_model, None, "gemini-decision-2"),
        frontier_provider: pick_str(&flags.frontier_provider, &env.frontier_provider, ws.map(|x| &x.frontier_provider), &user.frontier_provider, None, "gemini"),
        frontier_model: pick_str(&flags.frontier_model, &env.frontier_model, ws.map(|x| &x.frontier_model), &user.frontier_model, None, "gemini-4-helium"),
        frontier_url: pick_opt(&flags.frontier_url, &env.frontier_url, ws.map(|x| &x.frontier_url), &user.frontier_url, None),
        frontier_auth_env: pick_opt(&flags.frontier_auth_env, &env.frontier_auth_env, ws.map(|x| &x.frontier_auth_env), &user.frontier_auth_env, None),
        thinking_level: pick_str(&flags.thinking_level, &env.thinking_level, ws.map(|x| &x.thinking_level), &user.thinking_level, repo.map(|r| &r.thinking_level), "low"),
        allow_mutating,
        slice_min_chars,
        slice_neighbor_window,
        hooks_file: pick_opt(&flags.hooks_file, &env.hooks_file, ws.map(|x| &x.hooks_file), &user.hooks_file, Some(&repo_hooks)),
        default_pack: pick_opt(&flags.default_pack, &env.default_pack, ws.map(|x| &x.default_pack), &user.default_pack, repo.map(|r| &r.default_pack)),
        warnings,
    }
}

/// Reject obvious plaintext credentials in config files so secrets live only in env vars.
pub fn validate_no_plaintext_secrets(raw: &str, label: &str) -> Result<(), String> {
    let lower = raw.to_ascii_lowercase();
    for (needle, hint) in [
        ("authorization: bearer ", "literal Authorization Bearer header"),
        ("\"authorization\":", "literal Authorization header field"),
        ("authorization =", "literal Authorization header assignment"),
        ("sk-ant-", "Anthropic API key prefix"),
        ("sk-proj-", "OpenAI API key prefix"),
        ("aizas", "Google API key prefix"),
    ] {
        if lower.contains(needle) {
            return Err(format!(
                "refusing plaintext secret ({hint}) in {label}; store only an env var name in `auth_env`"
            ));
        }
    }
    Ok(())
}

/// Synthesize a live `RouterPack` directly from the user's registered MCP servers,
/// A2A peers, and ACP harnesses so `decflow chat` works without authoring TOML by hand.
pub fn build_pack_from_registries(
    resolved: &ResolvedConfig,
    mcp: &McpRegistryFile,
    agents: &AgentsRegistryFile,
) -> RouterPack {
    let mut tools = Vec::new();

    for srv in &mcp.servers {
        let names: Vec<String> = if srv.tools.is_empty() {
            vec![srv.name.clone()]
        } else {
            srv.tools.clone()
        };
        for tname in names {
            let idem = srv.idempotent_tools.iter().any(|x| x == &tname);
            tools.push(ToolSpec {
                id: format!("mcp_{}_{}", sanitize_id(&srv.name), sanitize_id(&tname)),
                description: if srv.description.is_empty() {
                    format!("MCP tool '{tname}' on server '{}'", srv.name)
                } else {
                    format!("{} (MCP {}:{tname})", srv.description, srv.name)
                },
                kind: ToolKind::Tool,
                transport: ToolTransport::Mcp,
                cost: 1.5,
                mutating: false,
                idempotent: idem,
                repeatable: false,
                cmd: srv.cmd.clone(),
                command: None,
                url: srv.url.clone(),
                mcp_tool: Some(tname),
                mcp_args: None,
                mcp_mode: Some(srv.mode.clone()),
                slots: BTreeMap::new(),
                cwd: None,
                auth_env: srv.auth_env.clone(),
                prompt: None,
                timeout_s: Some(60),
                cascade_pack: None,
                node_pack: None,
                requires_tools: vec![],
                min_prior_tools: 0,
                thinking_level: None,
                model: None,
                llm_provider: None,
                a2a_mode: None,
                a2a_context_id: None,
                required_inputs: vec![],
                verify_exact_fit: false,
                precondition_threshold: None,
                undo: None,
                works_if: None,
            });
        }
    }

    for peer in &agents.a2a_peers {
        tools.push(ToolSpec {
            id: format!("a2a_{}", sanitize_id(&peer.name)),
            description: if peer.description.is_empty() {
                format!("Delegate to remote A2A peer '{}' ({})", peer.name, peer.url)
            } else {
                peer.description.clone()
            },
            kind: ToolKind::CodingAgent,
            transport: ToolTransport::A2a,
            cost: 3.0,
            mutating: false,
            idempotent: true,
            repeatable: false,
            cmd: vec![],
            command: None,
            url: Some(peer.url.clone()),
            mcp_tool: None,
            mcp_args: None,
            mcp_mode: None,
            slots: BTreeMap::new(),
            cwd: None,
            auth_env: peer.auth_env.clone(),
            prompt: None,
            timeout_s: Some(60),
            cascade_pack: None,
            node_pack: None,
            requires_tools: vec![],
            min_prior_tools: 0,
            thinking_level: None,
            model: None,
            llm_provider: None,
            a2a_mode: Some(peer.mode.clone()),
            a2a_context_id: peer.context_id.clone(),
            required_inputs: vec![],
            verify_exact_fit: false,
            precondition_threshold: None,
                undo: None,
                works_if: None,
        });
    }

    for acp in &agents.acp_harnesses {
        tools.push(ToolSpec {
            id: format!("acp_{}", sanitize_id(&acp.name)),
            description: if acp.description.is_empty() {
                format!("Invoke ACP coding harness '{}' ({:?})", acp.name, acp.cmd)
            } else {
                acp.description.clone()
            },
            kind: ToolKind::CodingAgent,
            transport: ToolTransport::Acp,
            cost: 3.0,
            mutating: false,
            idempotent: true,
            repeatable: false,
            cmd: acp.cmd.clone(),
            command: None,
            url: None,
            mcp_tool: None,
            mcp_args: None,
            mcp_mode: None,
            slots: BTreeMap::new(),
            cwd: acp.cwd.clone(),
            auth_env: None,
            prompt: None,
            timeout_s: acp.timeout_s.or(Some(120)),
            cascade_pack: None,
            node_pack: None,
            requires_tools: vec![],
            min_prior_tools: 0,
            thinking_level: None,
            model: None,
            llm_provider: None,
            a2a_mode: None,
            a2a_context_id: None,
            required_inputs: vec![],
            verify_exact_fit: false,
            precondition_threshold: None,
                undo: None,
                works_if: None,
        });
    }

    // Always keep a frontier synthesis option available in the synthesized pack.
    tools.push(ToolSpec {
        id: "frontier_answer".into(),
        description: format!(
            "Answer directly using configured LLM ({}/{})",
            resolved.frontier_provider.value, resolved.frontier_model.value
        ),
        kind: ToolKind::FrontierLlm,
        transport: ToolTransport::Subprocess,
        cost: 2.0,
        mutating: false,
        idempotent: true,
        repeatable: false,
        cmd: vec![],
        command: None,
        url: resolved.frontier_url.value.clone(),
        mcp_tool: None,
        mcp_args: None,
        mcp_mode: None,
        slots: BTreeMap::new(),
        cwd: None,
        auth_env: resolved.frontier_auth_env.value.clone(),
        prompt: None,
        timeout_s: None,
        cascade_pack: None,
        node_pack: None,
        requires_tools: vec![],
        min_prior_tools: 0,
        thinking_level: Some(resolved.thinking_level.value.clone()),
        model: Some(resolved.frontier_model.value.clone()),
        llm_provider: Some(resolved.frontier_provider.value.clone()),
        a2a_mode: None,
        a2a_context_id: None,
        required_inputs: vec![],
        verify_exact_fit: false,
        precondition_threshold: None,
                undo: None,
                works_if: None,
    });

    // Names that differ only in punctuation get the same id.
    for i in 1..tools.len() {
        while tools[..i].iter().any(|t| t.id == tools[i].id) {
            tools[i].id += &format!("_{i}");
        }
    }

    RouterPack {
        name: "interactive_workspace".into(),
        description: String::new(),
        goal: String::new(),
        decision_model: resolved.decision_model.value.clone(),
        frontier_model: resolved.frontier_model.value.clone(),
        frontier_provider: Some(resolved.frontier_provider.value.clone()),
        frontier_url: resolved.frontier_url.value.clone(),
        frontier_auth_env: resolved.frontier_auth_env.value.clone(),
        max_steps: 4,
        budget: 25.0,
        allow_mutating: resolved.allow_mutating.value,
        th_stop: 0.85,
        max_recurse_depth: 3,
        parallel_wave: false,
        wave_min_prob: 0.2,
        max_wave_size: 4,
        precondition_threshold: 0.5,
        precondition_on_missing: "escalate_human".into(),
        hooks: vec![],
        evidence_window: None,
        search: None,
        tools,
    }
}

fn sanitize_id(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c.to_ascii_lowercase() } else { '_' })
        .collect()
}

fn default_auto() -> String {
    "auto".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precedence_and_untrusted_repo_guard() {
        let mut user = DecflowSettings::default();
        user.frontier_model = Some("claude-sonnet-4-5".into());
        user.workspaces.insert(
            "/repo".into(),
            WorkspaceSettings {
                thinking_level: Some("medium".into()),
                ..Default::default()
            },
        );
        let repo = ProjectConfig {
            allow_mutating: Some(true),
            hooks_file: Some("./evil_hooks.toml".into()),
            thinking_level: Some("high".into()),
            ..Default::default()
        };
        let env = ConfigOverrides {
            frontier_provider: Some("anthropic".into()),
            ..Default::default()
        };
        let flags = ConfigOverrides {
            thinking_level: Some("low".into()),
            ..Default::default()
        };

        let res = resolve_config("/repo", &flags, &env, &user, Some(&repo));
        assert_eq!(res.frontier_model.value, "claude-sonnet-4-5");
        assert_eq!(res.frontier_model.source, ConfigSource::UserProfile);
        assert_eq!(res.frontier_provider.value, "anthropic");
        assert_eq!(res.frontier_provider.source, ConfigSource::Env);
        assert_eq!(res.thinking_level.value, "low");
        assert_eq!(res.thinking_level.source, ConfigSource::Flag);
        // Untrusted repo cannot escalate allow_mutating or attach hooks!
        assert!(!res.allow_mutating.value);
        assert!(res.hooks_file.value.is_none());
        assert_eq!(res.warnings.len(), 2);

        // Once trusted, repo defaults apply cleanly.
        user.trusted_workspaces.push("/repo".into());
        let res2 = resolve_config("/repo", &ConfigOverrides::default(), &ConfigOverrides::default(), &user, Some(&repo));
        assert!(res2.workspace_trusted);
        assert!(res2.allow_mutating.value);
        assert_eq!(res2.hooks_file.value.as_deref(), Some("./evil_hooks.toml"));
        assert_eq!(res2.thinking_level.value, "medium");
        assert_eq!(res2.thinking_level.source, ConfigSource::WorkspaceOverride);
        assert!(res2.warnings.is_empty());
    }

    #[test]
    fn rejects_plaintext_secrets_in_config() {
        assert!(validate_no_plaintext_secrets("Authorization: Bearer abc123", "mcp.toml").is_err());
        assert!(validate_no_plaintext_secrets("key = \"sk-proj-secret\"", "settings.json").is_err());
        assert!(validate_no_plaintext_secrets("auth_env = \"OPENAI_API_KEY\"", "mcp.toml").is_ok());
    }

    #[test]
    fn synthesizes_pack_from_mcp_a2a_acp_registries() {
        let resolved = resolve_config("/w", &ConfigOverrides::default(), &ConfigOverrides::default(), &DecflowSettings::default(), None);
        let mcp = McpRegistryFile {
            servers: vec![McpServerRef {
                name: "docs".into(),
                cmd: vec![],
                url: Some("http://127.0.0.1:8080/mcp".into()),
                mode: "auto".into(),
                auth_env: None,
                tools: vec!["search".into()],
                idempotent_tools: vec!["search".into()],
                description: "Search".into(),
            }],
        };
        let agents = AgentsRegistryFile {
            a2a_peers: vec![A2aPeerRef {
                name: "adk".into(),
                url: "http://127.0.0.1:8001".into(),
                mode: "auto".into(),
                context_id: None,
                auth_env: None,
                description: "ADK peer".into(),
            }],
            acp_harnesses: vec![AcpHarnessRef {
                name: "fx".into(),
                cmd: vec!["fx".into(), "acp".into()],
                cwd: None,
                timeout_s: Some(120),
                hooks_file: None,
                description: "fx coder".into(),
            }],
        };
        let pack = build_pack_from_registries(&resolved, &mcp, &agents);
        assert_eq!(pack.tools.len(), 4);
        assert_eq!(pack.tools[0].id, "mcp_docs_search");
        assert!(pack.tools[0].idempotent);
        assert_eq!(pack.tools[1].id, "a2a_adk");
        assert_eq!(pack.tools[2].id, "acp_fx");
        assert_eq!(pack.tools[3].id, "frontier_answer");
    }
}
