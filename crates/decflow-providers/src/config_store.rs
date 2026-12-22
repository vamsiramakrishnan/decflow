use decflow_core::{
    validate_no_plaintext_secrets, AgentsRegistryFile, ConfigOverrides, DecflowSettings,
    McpRegistryFile, ProjectConfig,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Atomic filesystem store for user profile & registry files under `~/.decflow/`
/// (override with `DECFLOW_HOME`). Enforces plaintext-secret rejection on read and write.
#[derive(Debug, Clone)]
pub struct ConfigStore {
    root: PathBuf,
}

impl ConfigStore {
    pub fn default_open() -> Self {
        let root = env::var("DECFLOW_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let home = env::var("HOME").unwrap_or_else(|_| ".".into());
                PathBuf::from(home).join(".decflow")
            });
        Self { root }
    }

    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn settings_path(&self) -> PathBuf {
        self.root.join("settings.json")
    }

    pub fn mcp_path(&self) -> PathBuf {
        self.root.join("mcp.toml")
    }

    pub fn agents_path(&self) -> PathBuf {
        self.root.join("agents.toml")
    }

    pub fn profiles_dir(&self) -> PathBuf {
        self.root.join("profiles")
    }

    pub fn project_config_path(workspace: &Path) -> PathBuf {
        workspace.join(".decflow.toml")
    }

    pub fn load_settings(&self) -> Result<DecflowSettings, String> {
        let p = self.settings_path();
        if !p.exists() {
            return Ok(DecflowSettings::default());
        }
        let raw = fs::read_to_string(&p).map_err(|e| format!("reading {}: {e}", p.display()))?;
        validate_no_plaintext_secrets(&raw, &p.display().to_string())?;
        serde_json::from_str(&raw).map_err(|e| format!("parsing {}: {e}", p.display()))
    }

    pub fn save_settings(&self, settings: &DecflowSettings) -> Result<(), String> {
        let raw = serde_json::to_string_pretty(settings)
            .map_err(|e| format!("encoding settings.json: {e}"))?;
        validate_no_plaintext_secrets(&raw, "settings.json")?;
        atomic_write(&self.settings_path(), &raw)
    }

    pub fn load_mcp(&self) -> Result<McpRegistryFile, String> {
        let p = self.mcp_path();
        if !p.exists() {
            return Ok(McpRegistryFile::default());
        }
        let raw = fs::read_to_string(&p).map_err(|e| format!("reading {}: {e}", p.display()))?;
        validate_no_plaintext_secrets(&raw, &p.display().to_string())?;
        toml::from_str(&raw).map_err(|e| format!("parsing {}: {e}", p.display()))
    }

    pub fn save_mcp(&self, reg: &McpRegistryFile) -> Result<(), String> {
        let raw = toml::to_string_pretty(reg).map_err(|e| format!("encoding mcp.toml: {e}"))?;
        validate_no_plaintext_secrets(&raw, "mcp.toml")?;
        atomic_write(&self.mcp_path(), &raw)
    }

    pub fn load_agents(&self) -> Result<AgentsRegistryFile, String> {
        let p = self.agents_path();
        if !p.exists() {
            return Ok(AgentsRegistryFile::default());
        }
        let raw = fs::read_to_string(&p).map_err(|e| format!("reading {}: {e}", p.display()))?;
        validate_no_plaintext_secrets(&raw, &p.display().to_string())?;
        toml::from_str(&raw).map_err(|e| format!("parsing {}: {e}", p.display()))
    }

    pub fn save_agents(&self, reg: &AgentsRegistryFile) -> Result<(), String> {
        let raw = toml::to_string_pretty(reg).map_err(|e| format!("encoding agents.toml: {e}"))?;
        validate_no_plaintext_secrets(&raw, "agents.toml")?;
        atomic_write(&self.agents_path(), &raw)
    }

    pub fn load_project(workspace: &Path) -> Result<Option<ProjectConfig>, String> {
        let p = Self::project_config_path(workspace);
        if !p.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&p).map_err(|e| format!("reading {}: {e}", p.display()))?;
        validate_no_plaintext_secrets(&raw, &p.display().to_string())?;
        let parsed: ProjectConfig =
            toml::from_str(&raw).map_err(|e| format!("parsing {}: {e}", p.display()))?;
        Ok(Some(parsed))
    }

    pub fn list_profiles(&self) -> Vec<String> {
        let dir = self.profiles_dir();
        let Ok(rd) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut names: Vec<String> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("toml") {
                    p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect();
        names.sort();
        names
    }

    pub fn save_profile(&self, name: &str, toml_content: &str) -> Result<PathBuf, String> {
        validate_no_plaintext_secrets(toml_content, name)?;
        let path = self.profiles_dir().join(format!("{name}.toml"));
        atomic_write(&path, toml_content)?;
        Ok(path)
    }

    pub fn load_profile(&self, name: &str) -> Result<String, String> {
        let path = self.profiles_dir().join(format!("{name}.toml"));
        let raw = fs::read_to_string(&path).map_err(|e| format!("reading profile '{name}': {e}"))?;
        validate_no_plaintext_secrets(&raw, &path.display().to_string())?;
        Ok(raw)
    }
}

/// Read environment overrides (`DECFLOW_*`) without touching any secrets.
pub fn env_config_overrides() -> ConfigOverrides {
    let get = |k: &str| env::var(k).ok().filter(|v| !v.trim().is_empty());
    let allow_mutating = get("DECFLOW_ALLOW_MUTATING").and_then(|v| match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Some(true),
        "0" | "false" | "no" => Some(false),
        _ => None,
    });
    ConfigOverrides {
        active_profile: get("DECFLOW_PROFILE"),
        decision_model: get("DECFLOW_DECISION_MODEL"),
        frontier_provider: get("DECFLOW_FRONTIER_PROVIDER").or_else(|| get("DECFLOW_PROVIDER")),
        frontier_model: get("DECFLOW_FRONTIER_MODEL").or_else(|| get("DECFLOW_MODEL")),
        frontier_url: get("DECFLOW_FRONTIER_URL"),
        frontier_auth_env: get("DECFLOW_FRONTIER_AUTH_ENV"),
        thinking_level: get("DECFLOW_THINKING_LEVEL"),
        allow_mutating,
        hooks_file: get("DECFLOW_HOOKS"),
        default_pack: get("DECFLOW_PACK"),
    }
}

fn atomic_write(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, content).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("renaming {} -> {}: {e}", tmp.display(), path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::{A2aPeerRef, McpServerRef};

    #[test]
    fn atomic_roundtrip_and_secret_rejection() {
        let dir = std::env::temp_dir().join(format!("decflow_cfg_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = ConfigStore::at(&dir);

        let mut s = DecflowSettings::default();
        s.frontier_model = Some("gpt-4.1".into());
        s.trusted_workspaces.push("/tmp/demo".into());
        store.save_settings(&s).unwrap();
        assert_eq!(store.load_settings().unwrap().frontier_model.as_deref(), Some("gpt-4.1"));

        let mcp = McpRegistryFile {
            servers: vec![McpServerRef {
                name: "s1".into(),
                cmd: vec![],
                url: Some("http://127.0.0.1:8080/mcp".into()),
                mode: "auto".into(),
                auth_env: Some("MCP_TOKEN".into()),
                tools: vec!["search".into()],
                idempotent_tools: vec!["search".into()],
                description: "demo".into(),
            }],
        };
        store.save_mcp(&mcp).unwrap();
        assert_eq!(store.load_mcp().unwrap().servers.len(), 1);

        let agents = AgentsRegistryFile {
            a2a_peers: vec![A2aPeerRef {
                name: "adk".into(),
                url: "http://127.0.0.1:8001".into(),
                mode: "auto".into(),
                context_id: None,
                auth_env: None,
                description: "".into(),
            }],
            acp_harnesses: vec![],
        };
        store.save_agents(&agents).unwrap();
        assert_eq!(store.load_agents().unwrap().a2a_peers.len(), 1);

        // Plaintext secret rejected!
        let mut bad = DecflowSettings::default();
        bad.frontier_auth_env = Some("sk-proj-notallowed".into());
        assert!(store.save_settings(&bad).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
