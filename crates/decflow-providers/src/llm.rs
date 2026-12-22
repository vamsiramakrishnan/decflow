use crate::gemini::GeminiProvider;
use decflow_core::{
    ApiUsage, DecisionProvider, DecisionRequest, DecisionResponse, FrontierProvider,
    FrontierRequest, FrontierResponse, ProviderError,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::sync::Arc;
use std::time::Duration;

/// Pluggable backend trait for adding any LLM API (OpenAI-compatible, Anthropic, Gemini,
/// local vLLM/Ollama/LiteLLM, or custom corporate gateways) without hardcoding `gemini-4-helium`.
pub trait FrontierBackend: Send + Sync {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError>;
}

/// Multi-provider `FrontierProvider` with automatic routing and custom backend registration.
///
/// Routing priority per call:
///   1. Explicit `req.provider` (`"gemini" | "openai" | "anthropic" | <custom>`)
///   2. Model-name prefix (`claude-*` -> `anthropic`, `gpt-*`/`o1*`/`o3*`/`o4*`/`openai/*`/`ollama/*`/`local/*` -> `openai`, `gemini-*` -> `gemini`)
///   3. Default provider (`DECFLOW_FRONTIER_PROVIDER`, defaults to `"gemini"`).
#[derive(Clone)]
pub struct MultiFrontierProvider {
    decision: Option<Arc<GeminiProvider>>,
    backends: HashMap<String, Arc<dyn FrontierBackend>>,
    default_provider: String,
    default_base_url: Option<String>,
    default_auth_env: Option<String>,
}

impl MultiFrontierProvider {
    pub fn from_env() -> Self {
        let gemini = GeminiProvider::from_env().ok().map(Arc::new);
        let default_provider = env::var("DECFLOW_FRONTIER_PROVIDER")
            .unwrap_or_else(|_| "gemini".into())
            .to_ascii_lowercase();
        let mut backends: HashMap<String, Arc<dyn FrontierBackend>> = HashMap::new();
        backends.insert(
            "gemini".into(),
            Arc::new(GeminiBackend {
                default_provider: gemini.clone(),
            }),
        );
        backends.insert("openai".into(), Arc::new(OpenAiCompatBackend));
        backends.insert("anthropic".into(), Arc::new(AnthropicBackend));
        Self {
            decision: gemini,
            backends,
            default_provider,
            default_base_url: None,
            default_auth_env: None,
        }
    }

    pub fn with_defaults(
        mut self,
        provider: Option<String>,
        base_url: Option<String>,
        auth_env: Option<String>,
    ) -> Self {
        if let Some(p) = provider {
            self.default_provider = p.to_ascii_lowercase();
        }
        if base_url.is_some() {
            self.default_base_url = base_url;
        }
        if auth_env.is_some() {
            self.default_auth_env = auth_env;
        }
        self
    }

    /// Register or replace a custom LLM backend cleanly.
    pub fn register_backend(
        mut self,
        name: impl Into<String>,
        backend: Arc<dyn FrontierBackend>,
    ) -> Self {
        self.backends.insert(name.into().to_ascii_lowercase(), backend);
        self
    }

    fn resolve_provider(&self, req: &FrontierRequest) -> String {
        if let Some(p) = &req.provider {
            return p.to_ascii_lowercase();
        }
        let m = req.model.to_ascii_lowercase();
        if m.starts_with("claude-") || m.starts_with("anthropic/") {
            "anthropic".into()
        } else if m.starts_with("gpt-")
            || m.starts_with("o1")
            || m.starts_with("o3")
            || m.starts_with("o4")
            || m.starts_with("openai/")
            || m.starts_with("ollama/")
            || m.starts_with("local/")
            || m.starts_with("openrouter/")
        {
            "openai".into()
        } else if m.starts_with("gemini-") {
            "gemini".into()
        } else {
            self.default_provider.clone()
        }
    }
}

impl DecisionProvider for MultiFrontierProvider {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        let Some(dec) = &self.decision else {
            return Err(ProviderError::Auth(
                "Decisions API requires GEMINI_API_KEY (or GOOGLE_API_KEY)".into(),
            ));
        };
        dec.decide(req)
    }
}

impl FrontierProvider for MultiFrontierProvider {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        let mut effective = req.clone();
        if effective.base_url.is_none() {
            effective.base_url = self.default_base_url.clone();
        }
        if effective.auth_env.is_none() {
            effective.auth_env = self.default_auth_env.clone();
        }
        let key = self.resolve_provider(&effective);
        let backend = self.backends.get(&key).ok_or_else(|| {
            ProviderError::Protocol(format!("no frontier LLM backend registered for '{key}'"))
        })?;
        backend.generate(&effective)
    }
}

struct GeminiBackend {
    default_provider: Option<Arc<GeminiProvider>>,
}

impl FrontierBackend for GeminiBackend {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        if req.base_url.is_none() && req.auth_env.is_none() {
            if let Some(p) = &self.default_provider {
                return p.generate(req);
            }
        }
        let key_var = req.auth_env.as_deref().unwrap_or("GEMINI_API_KEY");
        let api_key = env::var(key_var)
            .or_else(|_| {
                if req.auth_env.is_none() {
                    env::var("GOOGLE_API_KEY")
                } else {
                    Err(env::VarError::NotPresent)
                }
            })
            .map_err(|_| ProviderError::Auth(format!("env var '{key_var}' not set")))?;
        let base = req
            .base_url
            .clone()
            .or_else(|| env::var("GEMINI_BASE_URL").ok())
            .unwrap_or_else(|| "https://generativelanguage.googleapis.com".into());
        let model = req.model.strip_prefix("gemini/").unwrap_or(&req.model).to_string();
        let mut r = req.clone();
        r.model = model;
        GeminiProvider::new(api_key, base).generate(&r)
    }
}

/// OpenAI-compatible `/v1/chat/completions` backend — works with OpenAI, OpenRouter,
/// LiteLLM, vLLM, Groq, Together, and local Ollama (`http://localhost:11434/v1`).
struct OpenAiCompatBackend;

impl FrontierBackend for OpenAiCompatBackend {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        let base = req
            .base_url
            .clone()
            .or_else(|| env::var("OPENAI_BASE_URL").ok())
            .unwrap_or_else(|| {
                if req.model.starts_with("ollama/") {
                    "http://127.0.0.1:11434/v1".into()
                } else {
                    "https://api.openai.com/v1".into()
                }
            });
        let trimmed = base.trim_end_matches('/');
        let url = if trimmed.ends_with("/chat/completions") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/chat/completions")
        };
        let is_local = req.model.starts_with("ollama/")
            || req.model.starts_with("local/")
            || url.contains("127.0.0.1")
            || url.contains("localhost");
        let auth_var = req.auth_env.as_deref().unwrap_or("OPENAI_API_KEY");
        let api_key = env::var(auth_var).ok().filter(|v| !v.trim().is_empty());
        if api_key.is_none() && !is_local {
            return Err(ProviderError::Auth(format!(
                "env var '{auth_var}' not set for OpenAI-compatible endpoint {url}"
            )));
        }

        let clean_model = req
            .model
            .strip_prefix("openai/")
            .or_else(|| req.model.strip_prefix("ollama/"))
            .or_else(|| req.model.strip_prefix("local/"))
            .unwrap_or(&req.model);

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(120))
            .build();
        let mut http_req = agent.post(&url).set("Content-Type", "application/json");
        if let Some(tok) = api_key {
            http_req = http_req.set("Authorization", &format!("Bearer {tok}"));
        }

        let mut body = json!({
            "model": clean_model,
            "messages": [{ "role": "user", "content": req.input }],
        });
        if let Some(level) = &req.thinking_level {
            if matches!(level.as_str(), "low" | "medium" | "high")
                && (clean_model.starts_with("o1") || clean_model.starts_with("o3") || clean_model.starts_with("o4"))
            {
                body["reasoning_effort"] = json!(level);
            }
        }

        let raw: Value = match http_req.send_json(body) {
            Ok(r) => r
                .into_json()
                .map_err(|e| ProviderError::Protocol(format!("invalid OpenAI-compat JSON: {e}")))?,
            Err(ureq::Error::Status(code, r)) => {
                return Err(ProviderError::Transport(format!(
                    "OpenAI-compat HTTP {code} from {url}: {}",
                    r.into_string().unwrap_or_default()
                )));
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(ProviderError::Transport(format!("POST {url} failed: {t}")));
            }
        };

        let text = raw
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_string();
        let u = raw.get("usage").unwrap_or(&Value::Null);
        let usage = ApiUsage {
            total_input_tokens: u.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
            total_output_tokens: u.get("completion_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
            total_thought_tokens: u
                .get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(|x| x.as_u64())
                .unwrap_or(0),
            total_cached_tokens: u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|x| x.as_u64())
                .unwrap_or(0),
        };
        Ok(FrontierResponse {
            text,
            usage,
            model: raw
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or(&req.model)
                .to_string(),
        })
    }
}

/// Anthropic Messages API (`/v1/messages`) backend for Claude models.
struct AnthropicBackend;

impl FrontierBackend for AnthropicBackend {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        let base = req
            .base_url
            .clone()
            .or_else(|| env::var("ANTHROPIC_BASE_URL").ok())
            .unwrap_or_else(|| "https://api.anthropic.com".into());
        let trimmed = base.trim_end_matches('/');
        let url = if trimmed.ends_with("/messages") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/v1/messages")
        };
        let auth_var = req.auth_env.as_deref().unwrap_or("ANTHROPIC_API_KEY");
        let api_key = env::var(auth_var)
            .map_err(|_| ProviderError::Auth(format!("env var '{auth_var}' not set")))?;
        let clean_model = req.model.strip_prefix("anthropic/").unwrap_or(&req.model);

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(120))
            .build();
        let body = json!({
            "model": clean_model,
            "max_tokens": 2048,
            "messages": [{ "role": "user", "content": req.input }],
        });
        let raw: Value = match agent
            .post(&url)
            .set("Content-Type", "application/json")
            .set("x-api-key", &api_key)
            .set("anthropic-version", "2023-06-01")
            .send_json(body)
        {
            Ok(r) => r
                .into_json()
                .map_err(|e| ProviderError::Protocol(format!("invalid Anthropic JSON: {e}")))?,
            Err(ureq::Error::Status(code, r)) => {
                return Err(ProviderError::Transport(format!(
                    "Anthropic HTTP {code} from {url}: {}",
                    r.into_string().unwrap_or_default()
                )));
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(ProviderError::Transport(format!("POST {url} failed: {t}")));
            }
        };

        let text = raw
            .get("content")
            .and_then(|arr| arr.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter(|i| i.get("type").and_then(|t| t.as_str()) == Some("text"))
                    .filter_map(|i| i.get("text").and_then(|s| s.as_str()))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        let u = raw.get("usage").unwrap_or(&Value::Null);
        let usage = ApiUsage {
            total_input_tokens: u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
            total_output_tokens: u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
            total_thought_tokens: 0,
            total_cached_tokens: u.get("cache_read_input_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
        };
        Ok(FrontierResponse {
            text,
            usage,
            model: raw
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or(&req.model)
                .to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct EchoBackend(&'static str);
    impl FrontierBackend for EchoBackend {
        fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
            Ok(FrontierResponse {
                text: format!("{}:{}", self.0, req.model),
                usage: ApiUsage::default(),
                model: req.model.clone(),
            })
        }
    }

    #[test]
    fn routes_models_across_registered_backends_without_hardcoding_gemini() {
        let p = MultiFrontierProvider::from_env()
            .register_backend("gemini", Arc::new(EchoBackend("gem")))
            .register_backend("openai", Arc::new(EchoBackend("oai")))
            .register_backend("anthropic", Arc::new(EchoBackend("ant")))
            .register_backend("custom_gw", Arc::new(EchoBackend("gw")));

        let mk = |model: &str, prov: Option<&str>| FrontierRequest {
            model: model.into(),
            input: "hi".into(),
            thinking_level: None,
            provider: prov.map(|s| s.into()),
            base_url: None,
            auth_env: None,
        };
        assert_eq!(p.generate(&mk("gemini-4-helium", None)).unwrap().text, "gem:gemini-4-helium");
        assert_eq!(p.generate(&mk("claude-sonnet-4-5", None)).unwrap().text, "ant:claude-sonnet-4-5");
        assert_eq!(p.generate(&mk("gpt-4.1", None)).unwrap().text, "oai:gpt-4.1");
        assert_eq!(p.generate(&mk("ollama/llama3.3", None)).unwrap().text, "oai:ollama/llama3.3");
        assert_eq!(p.generate(&mk("my-model", Some("custom_gw"))).unwrap().text, "gw:my-model");
    }
}
