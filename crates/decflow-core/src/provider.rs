use crate::ledger::DelegateEnvelope;
use crate::spec::ToolSpec;
use crate::telemetry::ApiUsage;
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

/// Closed-set question sent to a Decisions provider (`v1beta/decisions`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionQuestion {
    Noul {
        instructions: String,
    },
    Choice {
        instructions: String,
        criteria: BTreeMap<String, String>,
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
    pub input: String,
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
    pub input: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierResponse {
    pub text: String,
    #[serde(default)]
    pub usage: ApiUsage,
    #[serde(default)]
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolOutput {
    pub evidence: Option<String>,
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

/// Trait implemented by safe subprocess/ACP/A2A/MCP/bash adapters or host callbacks.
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
}
