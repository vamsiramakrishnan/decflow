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
        let request = self.agent.post(&url).set("x-goog-api-key", &self.api_key);
        crate::http::post_json(request, body, path)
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

fn is_valid_question_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Deterministically map arbitrary question keys (spaces, dots, >64 chars) into
/// `/v1beta/decisions`-safe `[A-Za-z0-9_-]{1,64}` IDs with an 8-hex SHA-256 collision guard.
pub fn sanitize_question_id(orig: &str) -> String {
    if is_valid_question_id(orig) {
        return orig.to_string();
    }
    let slug: String = orig
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(54)
        .collect();
    let trimmed = slug.trim_matches('_');
    let prefix = if trimmed.is_empty() { "q" } else { trimmed };
    let digest = decflow_core::sha256_hex(orig.as_bytes());
    format!("{prefix}_{}", &digest[..8])
}

/// Request body for `/v1beta/decisions`, plus the map from wire ids back to question keys.
fn decide_body(req: &DecisionRequest) -> (Value, BTreeMap<String, String>) {
    let mut wire_questions = BTreeMap::new();
    let mut wire_to_orig = BTreeMap::new();
    for (orig_k, q) in &req.questions {
        let wire_k = sanitize_question_id(orig_k);
        wire_to_orig.insert(wire_k.clone(), orig_k.clone());
        wire_questions.insert(wire_k, q);
    }
    let body = json!({
        "model": req.model,
        "input": req.input,
        "questions": wire_questions,
    });
    (body, wire_to_orig)
}

impl DecisionProvider for GeminiProvider {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        let (body, wire_to_orig) = decide_body(req);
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
            let orig_k = wire_to_orig.get(k).cloned().unwrap_or_else(|| k.clone());
            answers.insert(orig_k, parsed);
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

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::DecisionQuestion;

    #[test]
    fn choice_options_keep_their_order_in_the_request_body() {
        let criteria = ["c", "a", "b"].iter().map(|k| (k.to_string(), "v".to_string())).collect();
        let question = DecisionQuestion::Choice { instructions: "i".into(), criteria };
        let req = DecisionRequest {
            model: "m".into(),
            input: "x".into(),
            questions: BTreeMap::from([("q".to_string(), question)]),
        };
        let body = decide_body(&req).0.to_string();
        assert!(body.contains(r#""criteria":{"c":"v","a":"v","b":"v"}"#), "{body}");
    }

    #[test]
    fn sanitizes_question_ids_within_limit_and_avoids_collisions() {
        assert_eq!(sanitize_question_id("valid_key-123"), "valid_key-123");
        let a = sanitize_question_id("Cap On Liability");
        let b = sanitize_question_id("Cap.On.Liability");
        assert_ne!(a, b);
        for s in [&a, &b] {
            assert!(is_valid_question_id(s));
        }
        let long = "a".repeat(120) + " end";
        let ls = sanitize_question_id(&long);
        assert!(is_valid_question_id(&ls));
    }
}
