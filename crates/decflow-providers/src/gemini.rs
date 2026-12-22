use decflow_core::{
    ApiUsage, DecisionAnswer, DecisionProvider, DecisionRequest, DecisionResponse,
    FrontierProvider, FrontierRequest, FrontierResponse, ProviderError,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::time::Duration;

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Native REST client for Gemini Decisions (`/v1beta/decisions`) and
/// Gemini Interactions (`/v1beta/interactions`), built on `ureq` + `rustls`
/// (zero async runtime bloat, fast CLI cold start).
#[derive(Clone)]
pub struct GeminiProvider {
    api_key: String,
    base_url: String,
    agent: ureq::Agent,
}

impl GeminiProvider {
    pub fn from_env() -> Result<Self, ProviderError> {
        let key = env::var("GEMINI_API_KEY")
            .or_else(|_| env::var("GOOGLE_API_KEY"))
            .map_err(|_| {
                ProviderError::Auth("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set".into())
            })?;
        if key.trim().is_empty() {
            return Err(ProviderError::Auth("GEMINI_API_KEY is empty".into()));
        }
        let base_url = env::var("GEMINI_BASE_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.into());
        Ok(Self::new(key, base_url))
    }

    pub fn new(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(120))
            .timeout_write(Duration::from_secs(30))
            .build();
        Self {
            api_key: api_key.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            agent,
        }
    }

    fn post_json(&self, path: &str, body: &Value) -> Result<Value, ProviderError> {
        let url = format!("{}{path}", self.base_url);
        let resp = self
            .agent
            .post(&url)
            .set("x-goog-api-key", &self.api_key)
            .set("Content-Type", "application/json")
            .send_json(body.clone());

        match resp {
            Ok(ok) => ok
                .into_json::<Value>()
                .map_err(|e| ProviderError::Protocol(format!("invalid JSON body: {e}"))),
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                let snippet: String = text.chars().take(500).collect();
                Err(ProviderError::Transport(format!("HTTP {code} from {path}: {snippet}")))
            }
            Err(ureq::Error::Transport(t)) => {
                Err(ProviderError::Transport(format!("request to {path} failed: {t}")))
            }
        }
    }
}

fn parse_usage(v: &Value) -> ApiUsage {
    let u = v.get("usage").unwrap_or(&Value::Null);
    ApiUsage {
        total_input_tokens: u.get("total_input_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
        total_output_tokens: u.get("total_output_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
        total_thought_tokens: u.get("total_thought_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
        total_cached_tokens: u.get("total_cached_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
    }
}

impl DecisionProvider for GeminiProvider {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        let body = json!({
            "model": req.model,
            "input": req.input,
            "questions": req.questions,
        });
        let raw = self.post_json("/v1beta/decisions", &body)?;
        let usage = parse_usage(&raw);
        let ans_obj = raw
            .get("answers")
            .and_then(|v| v.as_object())
            .ok_or_else(|| ProviderError::Protocol("missing 'answers' object".into()))?;

        let mut answers = BTreeMap::new();
        for (k, v) in ans_obj {
            let parsed: DecisionAnswer = serde_json::from_value(v.clone()).map_err(|e| {
                ProviderError::Protocol(format!("failed parsing answer '{k}': {e}"))
            })?;
            answers.insert(k.clone(), parsed);
        }
        Ok(DecisionResponse { answers, usage })
    }
}

impl FrontierProvider for GeminiProvider {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        let mut body = json!({
            "model": req.model,
            "input": req.input,
        });
        if let Some(level) = &req.thinking_level {
            if !level.is_empty() && level != "default" {
                body["generation_config"] = json!({ "thinking_level": level });
            }
        }
        let raw = self.post_json("/v1beta/interactions", &body)?;
        let usage = parse_usage(&raw);
        let model = raw
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(&req.model)
            .to_string();

        // Extract text strictly from `steps` where `type == "model_output"`.
        let mut out_parts = Vec::new();
        if let Some(steps) = raw.get("steps").and_then(|v| v.as_array()) {
            for step in steps {
                if step.get("type").and_then(|t| t.as_str()) == Some("model_output") {
                    if let Some(contents) = step.get("content").and_then(|c| c.as_array()) {
                        for c in contents {
                            if c.get("type").and_then(|t| t.as_str()) == Some("text") {
                                if let Some(t) = c.get("text").and_then(|x| x.as_str()) {
                                    out_parts.push(t);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fallback if a proxy returns top-level `output_text`.
        let text = if out_parts.is_empty() {
            raw.get("output_text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string()
        } else {
            out_parts.join("")
        };

        Ok(FrontierResponse { text, usage, model })
    }
}
