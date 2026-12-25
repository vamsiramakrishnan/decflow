use crate::input::{Media, Input};
use crate::ledger::DelegateEnvelope;
use crate::spec::ToolSpec;
use crate::telemetry::ApiUsage;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("authentication missing or invalid: {0}")]
    Auth(String),
    #[error("transport error: {0}")]
    Transport(String),
    #[error("invalid response from provider: {0}")]
    Protocol(String),
    #[error("tool execution error ({0}): {1}")]
    Tool(String, String),
}

/// Options of a choice question, as label to meaning. They are sent in this order.
pub type Criteria = IndexMap<String, String>;

/// Closed-set question sent to a Decisions provider (`v1beta/decisions`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionQuestion {
    Noul {
        instructions: String,
    },
    Choice {
        instructions: String,
        criteria: Criteria,
    },
    Score {
        instructions: String,
    },
}

/// Calibrated answer returned by a Decisions provider (0 output tokens).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionAnswer {
    Noul {
        noul: f64,
        confidence: f64,
    },
    Choice {
        choice: String,
        confidence: f64,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        score: f64,
        #[serde(default)]
        confidence: f64,
    },
}

impl DecisionAnswer {
    pub fn as_noul(&self) -> f64 {
        match self {
            DecisionAnswer::Noul { noul, .. } => *noul,
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionRequest {
    pub model: String,
    pub input: Input,
    pub questions: BTreeMap<String, DecisionQuestion>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResponse {
    pub answers: BTreeMap<String, DecisionAnswer>,
    #[serde(default)]
    pub usage: ApiUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierRequest {
    pub model: String,
    pub input: Input,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
    /// Optional provider backend override: `"gemini"`, `"openai"` (incl. OpenRouter/vLLM/Ollama), or `"anthropic"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Optional endpoint base URL override (e.g. `http://localhost:11434/v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Optional env var name holding the API key for this request (never hardcoded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_env: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierResponse {
    pub text: String,
    #[serde(default)]
    pub usage: ApiUsage,
    #[serde(default)]
    pub model: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolOutput {
    pub evidence: Option<String>,
    /// Pictures that belong with `evidence`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Media>,
    #[serde(default)]
    pub resolved: BTreeMap<String, Value>,
}

/// Trait implemented by native REST providers, WASM `fetch` adapters, or test mocks.
pub trait DecisionProvider {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError>;
}

/// Trait implemented by Interactions REST providers, OpenAI-compatible adapters, or mocks.
pub trait FrontierProvider {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError>;
}

/// Runtime execution context passed to `ToolExecutor` implementations.
/// Carries dynamic hooks and deterministic `execution_id` without exposing Lane 3.
pub struct ExecutionContext<'a> {
    pub allow_mutating: bool,
    pub execution_id: &'a str,
    pub hooks: &'a crate::hooks::HookChain,
    pub hook_handler: &'a dyn crate::hooks::HookHandler,
}

/// Trait implemented by safe subprocess/ACP/A2A/MCP/bash adapters, extensible registries, or host callbacks.
pub trait ToolExecutor {
    fn execute(&self, tool: &ToolSpec, envelope: &DelegateEnvelope) -> Result<ToolOutput, ProviderError>;

    /// Policy-aware hook used by bidirectional protocols such as ACP `session/request_permission`.
    fn execute_with_policy(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        _allow_mutating: bool,
    ) -> Result<ToolOutput, ProviderError> {
        self.execute(tool, envelope)
    }

    /// Full hook-aware execution path (preferred by `ToolRouter`).
    fn execute_with_context(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        self.execute_with_policy(tool, envelope, ctx.allow_mutating)
    }

    /// Batch execution hook for speculative parallel read-only `VoI` waves.
    /// Defaults to sequential execution so non-`Sync` custom/WASM executors stay compatible.
    fn execute_batch(
        &self,
        items: &[(&ToolSpec, &DelegateEnvelope, String)],
        ctx_base: &ExecutionContext<'_>,
    ) -> Vec<Result<ToolOutput, ProviderError>> {
        items
            .iter()
            .map(|(tool, env, exec_id)| {
                let item_ctx = ExecutionContext {
                    allow_mutating: ctx_base.allow_mutating,
                    execution_id: exec_id,
                    hooks: ctx_base.hooks,
                    hook_handler: ctx_base.hook_handler,
                };
                self.execute_with_context(tool, env, &item_ctx)
            })
            .collect()
    }
}
