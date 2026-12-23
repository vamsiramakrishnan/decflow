use crate::facts::{validate_rules, FactRule};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Declarative spec for a single closed-set check inside `SharedContextCascade` or `decflow cascade`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CheckSpec {
    Noul {
        key: String,
        instructions: String,
        #[serde(default = "default_half")]
        threshold: f64,
    },
    Bipolar {
        key: String,
        pos_instructions: String,
        neg_instructions: String,
        #[serde(default = "default_entailment")]
        pos_label: String,
        #[serde(default = "default_contradiction")]
        neg_label: String,
        #[serde(default = "default_not_mentioned")]
        default_label: String,
        #[serde(default = "default_th_pos")]
        th_pos: f64,
        #[serde(default = "default_th_neg")]
        th_neg: f64,
        #[serde(default)]
        hint: Option<String>,
    },
    PermutedChoice {
        key: String,
        instructions: String,
        criteria: BTreeMap<String, String>,
        #[serde(default = "default_orders")]
        n_orders: usize,
        #[serde(default = "default_seed")]
        seed: u64,
        /// Optional paired Bipolar affirmative probe issued in the SAME single-prefill call
        /// to compute `tension = min(p_pos, p_neg)` and distinguish epistemic boundary conflict
        /// from genuine abstention/ambiguity (`maybe` / `C`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tension_pos_instructions: Option<String>,
        /// Optional paired Bipolar negative/counter-evidence probe (must be set with `tension_pos_instructions`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tension_neg_instructions: Option<String>,
        /// Optional per-check override for the tension escalation threshold (defaults to `config.min_tension`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tension_threshold: Option<f64>,
        /// When tension probes are set and `tension_only = true` (default), suppress scalar
        /// entropy/margin escalation so ambiguous ground-truth classes stay on the calibrated fast tier.
        #[serde(default = "default_true")]
        tension_only: bool,
    },
    /// A direct question plus smaller yes/no facts, all asked in the same call. Written rules
    /// turn the facts into a label. If the rules and the direct answer disagree, something is
    /// wrong even when both look sure, so the check is escalated.
    Composed {
        key: String,
        /// The direct question.
        instructions: String,
        /// Allowed labels and what each one means.
        criteria: BTreeMap<String, String>,
        /// Fact name to yes/no question.
        facts: BTreeMap<String, String>,
        rules: Vec<FactRule>,
        /// A fact is true at or above this probability.
        #[serde(default = "default_fact_yes")]
        fact_yes: f64,
        /// A fact is false at or below this probability. Between the two it is unknown.
        #[serde(default = "default_fact_no")]
        fact_no: f64,
        #[serde(default)]
        on_disagreement: OnDisagreement,
    },
}

/// What to do when the rules are settled but the direct answer is a different label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnDisagreement {
    #[default]
    Escalate,
    /// Trust the rules. The disagreement is still visible in `scores["direct_agrees"]`.
    UseRules,
}

impl CheckSpec {
    pub fn key(&self) -> &str {
        match self {
            CheckSpec::Noul { key, .. }
            | CheckSpec::Bipolar { key, .. }
            | CheckSpec::PermutedChoice { key, .. }
            | CheckSpec::Composed { key, .. } => key,
        }
    }

    /// Every label a valid answer to this check may have.
    pub fn allowed_labels(&self) -> Vec<&str> {
        match self {
            CheckSpec::Noul { .. } => vec!["yes", "no"],
            CheckSpec::Bipolar { pos_label, neg_label, default_label, .. } => {
                vec![pos_label, neg_label, default_label]
            }
            CheckSpec::PermutedChoice { criteria, .. } | CheckSpec::Composed { criteria, .. } => {
                criteria.keys().map(String::as_str).collect()
            }
        }
    }

    /// Find mistakes in the check itself, before any model call.
    pub fn validate(&self) -> Result<(), String> {
        let problem = match self {
            CheckSpec::PermutedChoice { tension_pos_instructions: p, tension_neg_instructions: n, .. }
                if p.is_some() != n.is_some() =>
            {
                Err("must specify both tension_pos_instructions and tension_neg_instructions together".to_string())
            }
            CheckSpec::PermutedChoice { criteria, .. } if criteria.is_empty() => {
                Err("needs at least one label in criteria".to_string())
            }
            CheckSpec::Composed { criteria, facts, rules, fact_yes, fact_no, .. } => {
                if fact_no >= fact_yes {
                    Err(format!("fact_no ({fact_no}) must be below fact_yes ({fact_yes})"))
                } else {
                    validate_rules(
                        rules,
                        &facts.keys().map(String::as_str).collect(),
                        &criteria.keys().map(String::as_str).collect(),
                    )
                }
            }
            _ => Ok(()),
        };
        problem.map_err(|e| format!("check '{}' {e}", self.key()))
    }

    /// The whole question as the frontier model needs it: full instructions, and what each
    /// label means. `slice_hint` is the short form used to score sections for relevance.
    pub fn full_question(&self) -> String {
        match self {
            CheckSpec::Noul { instructions, .. } => instructions.clone(),
            CheckSpec::Bipolar {
                pos_instructions,
                neg_instructions,
                pos_label,
                neg_label,
                default_label,
                hint,
                ..
            } => {
                let claim = hint.as_ref().map(|h| format!("{h}\n")).unwrap_or_default();
                format!(
                    "{claim}Label `{pos_label}` if yes to: {pos_instructions}\n\
                     Label `{neg_label}` if yes to: {neg_instructions}\n\
                     Label `{default_label}` if neither."
                )
            }
            CheckSpec::PermutedChoice { instructions, criteria, .. } => {
                let labels: Vec<String> = criteria.iter().map(|(k, v)| format!("Label `{k}`: {v}")).collect();
                format!("{instructions}\n{}", labels.join("\n"))
            }
            CheckSpec::Composed { instructions, criteria, facts, rules, .. } => {
                let labels = criteria.iter().map(|(k, v)| format!("Label `{k}`: {v}"));
                let facts = facts.iter().map(|(k, v)| format!("- {k}: {v}"));
                let rules = rules.iter().map(|r| {
                    let when: Vec<String> = r.when.iter().map(|(f, v)| format!("{f} is {v}")).collect();
                    format!("- Label `{}` when {}.", r.label, when.join(" and "))
                });
                let join = |lines: Vec<String>| lines.join("\n");
                format!(
                    "{instructions}\n{}\nDecide these facts first:\n{}\nThen apply these rules:\n{}",
                    join(labels.collect()),
                    join(facts.collect()),
                    join(rules.collect())
                )
            }
        }
    }

    pub fn slice_hint(&self) -> String {
        match self {
            CheckSpec::Noul { instructions, .. } | CheckSpec::PermutedChoice { instructions, .. } => {
                instructions.chars().take(240).collect()
            }
            CheckSpec::Composed { instructions, facts, .. } => {
                let facts: Vec<String> = facts.values().map(|f| f.chars().take(140).collect()).collect();
                let question: String = instructions.chars().take(240).collect();
                format!("{question} | Facts: {}", facts.join(" "))
            }
            CheckSpec::Bipolar {
                hint: Some(h), ..
            } => h.clone(),
            CheckSpec::Bipolar {
                pos_instructions,
                neg_instructions,
                ..
            } => {
                let p: String = pos_instructions.chars().take(140).collect();
                let n: String = neg_instructions.chars().take(140).collect();
                format!("Affirm: {p} | Negate: {n}")
            }
        }
    }
}

/// Configuration for `SharedContextCascade` (empirically validated defaults).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeConfig {
    #[serde(default = "default_decision_model")]
    pub decision_model: String,
    #[serde(default = "default_frontier_model")]
    pub frontier_model: String,
    #[serde(default)]
    pub frontier_provider: Option<String>,
    #[serde(default)]
    pub frontier_url: Option<String>,
    #[serde(default)]
    pub frontier_auth_env: Option<String>,
    #[serde(default = "default_thinking_level")]
    pub thinking_level: Option<String>,
    #[serde(default = "default_min_tension")]
    pub min_tension: f64,
    #[serde(default = "default_max_ne")]
    pub max_norm_entropy: f64,
    #[serde(default = "default_true")]
    pub slice_chunks: bool,
    /// Empirically validated default: keep full context <= 16k chars; slice only > 16k chars.
    #[serde(default = "default_slice_min_chars")]
    pub slice_min_chars: usize,
    #[serde(default = "default_slice_threshold")]
    pub slice_threshold: f64,
    #[serde(default = "default_max_slice_chunks")]
    pub max_slice_chunks: usize,
    /// Expand each semantic chunk hit by ±1 neighbor chunk to preserve carve-outs/definitions.
    #[serde(default = "default_neighbor_window")]
    pub slice_neighbor_window: usize,
    /// Optional doc-level EV gating: if max uncertainty across all checks stays below
    /// this value (on a 0..1 scale), skip frontier escalation for the entire document.
    #[serde(default)]
    pub doc_ev_threshold: Option<f64>,
    #[serde(default)]
    pub bypass_above_chars: Option<usize>,
    #[serde(default)]
    pub frontier_preamble: Option<String>,
    /// Lower bound of the uncertain probability band for `CheckSpec::Noul` escalation.
    #[serde(default = "default_noul_esc_low")]
    pub noul_esc_low: f64,
    /// Upper bound of the uncertain probability band for `CheckSpec::Noul` escalation.
    #[serde(default = "default_noul_esc_high")]
    pub noul_esc_high: f64,
    /// Score slices independently per flagged check so common checks cannot starve rare checks.
    #[serde(default = "default_true")]
    pub slice_per_check: bool,
    /// Top chunks/sections guaranteed per flagged check when `slice_per_check = true`.
    #[serde(default = "default_slice_per_check_k")]
    pub slice_per_check_k: usize,
    /// Target fine-chunk size for long-document slicing.
    #[serde(default = "default_slice_chunk_chars")]
    pub slice_chunk_chars: usize,
    /// Character overlap between adjacent chunks to preserve cross-boundary clauses/carve-outs.
    #[serde(default = "default_slice_overlap_chars")]
    pub slice_overlap_chars: usize,
    /// Max section/chunk questions issued per decision request during coarse-to-fine slicing.
    #[serde(default = "default_slice_max_q")]
    pub slice_max_questions_per_call: usize,
    /// Prepend chunk 0 (document preamble/header) when slicing drops chunks, reducing
    /// out-of-context false positives on isolated boilerplate or defined-term references.
    #[serde(default = "default_true")]
    pub slice_preamble_anchor: bool,
    /// Lowest `scores["confidence"]` at which the fast answer to a check is accepted, by check
    /// key. A less sure answer is escalated. A value above 1 always escalates.
    /// `decflow eval --target-error` can choose these from labelled data.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub min_confidence: BTreeMap<String, f64>,
    /// Adaptive per-check escalation rule chosen from labelled data (`never`, `always`,
    /// `confidence`, `tension`, or `hybrid`). Takes precedence over legacy scalar thresholds
    /// for that check while still escalating missing/`unresolved` fast answers.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub escalation_policy: BTreeMap<String, EscalationRule>,
}

/// Adaptive per-check rule controlling when a fast answer escalates to the frontier model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum EscalationRule {
    /// Stay on the fast tier unless the fast answer is missing/unresolved.
    Never,
    /// Always escalate to the frontier model.
    Always,
    /// Escalate when `scores["confidence"] < threshold`.
    Confidence { threshold: f64 },
    /// Escalate when bipolar `scores["tension"] >= threshold`.
    Tension { threshold: f64 },
    /// Escalate when either `scores["confidence"] < min_confidence` or `scores["tension"] >= max_tension`.
    Hybrid { min_confidence: f64, max_tension: f64 },
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            decision_model: default_decision_model(),
            frontier_model: default_frontier_model(),
            frontier_provider: None,
            frontier_url: None,
            frontier_auth_env: None,
            thinking_level: default_thinking_level(),
            min_tension: default_min_tension(),
            max_norm_entropy: default_max_ne(),
            slice_chunks: true,
            slice_min_chars: default_slice_min_chars(),
            slice_threshold: default_slice_threshold(),
            max_slice_chunks: default_max_slice_chunks(),
            slice_neighbor_window: default_neighbor_window(),
            doc_ev_threshold: None,
            bypass_above_chars: None,
            frontier_preamble: None,
            noul_esc_low: default_noul_esc_low(),
            noul_esc_high: default_noul_esc_high(),
            slice_per_check: true,
            slice_per_check_k: default_slice_per_check_k(),
            slice_chunk_chars: default_slice_chunk_chars(),
            slice_overlap_chars: default_slice_overlap_chars(),
            slice_max_questions_per_call: default_slice_max_q(),
            slice_preamble_anchor: true,
            min_confidence: BTreeMap::new(),
            escalation_policy: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadePack {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub config: CascadeConfig,
    pub checks: Vec<CheckSpec>,
}

/// Closed-set typed argument slot extracted inside the SAME batched `gemini-decision-2`
/// routing call — prevents free-form argument hallucination while avoiding tool-menu blowup.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SlotSpec {
    Enum {
        instructions: String,
        values: BTreeMap<String, String>,
    },
    Bool {
        instructions: String,
        #[serde(default = "default_half")]
        threshold: f64,
    },
    Score {
        instructions: String,
    },
}

/// Declarative tool kinds selectable via closed-set `ToolRouter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    Tool,
    SelfRecurse,
    CodingAgent,
    FrontierLlm,
    Stop,
    EscalateHuman,
}

/// Unified downstream invocation transport behind the single closed-set `ToolSpec` contract.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolTransport {
    /// Direct `shell=false` binary receiving `decflow.delegate.v1` JSON on stdin (default).
    #[default]
    Subprocess,
    /// Local `/bin/bash -c <command>` receiving `DelegateEnvelope` on stdin and `DECFLOW_INPUT_ID`.
    Bash,
    /// Model Context Protocol (`tools/call`) over stdio (`cmd`) or HTTP (`url`).
    /// Supports both stateless `2026-07-28` and legacy `2025-11-25` handshake modes.
    Mcp,
    /// Agent Client Protocol (stdio JSON-RPC 2.0: `initialize` -> `session/new` -> `session/prompt`)
    /// for driving any coding harness (`fx acp`, `gemini --acp`, Claude Code, Codex, etc.).
    Acp,
    /// Agent2Agent v1.0 HTTP JSON-RPC 2.0 (`message/send`, optional `/.well-known/agent-card.json`).
    A2a,
}

/// Closed-set precondition / required-input declaration verified in Stage 2 of `ToolRouter`
/// (separates intent matching from grounded argument availability so the harness never
/// fabricates missing arguments or over-dispatches on underspecified requests).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequiredInputSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_instructions: Option<String>,
}

/// Pure helper extracting `RequiredInputSpec` entries from a standard JSON Schema object
/// (`{ "required": [...], "properties": { name: { "description": ... } } }`).
pub fn required_inputs_from_json_schema(schema: &serde_json::Value) -> Vec<RequiredInputSpec> {
    let Some(req) = schema.get("required").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let props = schema.get("properties").and_then(|v| v.as_object());
    let mut out = Vec::new();
    for item in req {
        let Some(name) = item.as_str() else {
            continue;
        };
        let prop = props.and_then(|p| p.get(name));
        let desc = prop
            .and_then(|p| p.get("description"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let ty = prop
            .and_then(|p| p.get("type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let description = match (ty.is_empty(), desc.is_empty()) {
            (false, false) => format!("({ty}) {desc}"),
            (false, true) => format!("({ty})"),
            (true, false) => desc,
            (true, true) => String::new(),
        };
        out.push(RequiredInputSpec {
            name: name.to_string(),
            description,
            check_instructions: None,
        });
    }
    out
}

/// Declarative `ToolSpec` — unified contract across local tools, bash, MCP, ACP, A2A,
/// recursive subgraphs (`Cascade`/`Router`/`Domain`/`Dag`), and frontier LLM leaves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub id: String,
    pub description: String,
    pub kind: ToolKind,
    #[serde(default)]
    pub transport: ToolTransport,
    #[serde(default = "default_one")]
    pub cost: f64,
    #[serde(default)]
    pub mutating: bool,
    /// Required safety choice for crash-resume durability (like libfx).
    #[serde(default = "default_true")]
    pub idempotent: bool,
    #[serde(default)]
    pub repeatable: bool,
    /// Command + args executed with `shell=false` (`subprocess`, stdio `mcp`, `acp`).
    #[serde(default)]
    pub cmd: Vec<String>,
    /// Explicit shell script string for `transport = "bash"` (runs `/bin/bash -c <command>`).
    #[serde(default)]
    pub command: Option<String>,
    /// Remote HTTP endpoint URL for `a2a` or HTTP `mcp`.
    #[serde(default)]
    pub url: Option<String>,
    /// MCP tool name for `transport = "mcp"` (defaults to `self.id`).
    #[serde(default)]
    pub mcp_tool: Option<String>,
    /// Static/base arguments JSON merged into MCP `tools/call` params.
    #[serde(default)]
    pub mcp_args: Option<serde_json::Value>,
    /// MCP handshake mode: `"auto"` (default), `"stateless"` (2026-07-28), or `"legacy"` (2025-11-25).
    #[serde(default)]
    pub mcp_mode: Option<String>,
    /// Closed-set typed parameter slots extracted in the same batched decision call.
    #[serde(default)]
    pub slots: BTreeMap<String, SlotSpec>,
    /// Working directory for `subprocess`, `bash`, stdio `mcp`, and `acp` (`session/new`).
    #[serde(default)]
    pub cwd: Option<String>,
    /// Environment variable name holding Bearer token for `a2a` / HTTP `mcp` (never hardcoded!).
    #[serde(default)]
    pub auth_env: Option<String>,
    /// Optional inline prompt for `frontier_llm` tools (or task prompt prefix for `acp`/`a2a`).
    #[serde(default)]
    pub prompt: Option<String>,
    /// Optional per-tool timeout in seconds (default 60s for HTTP/tools, 120s for ACP).
    #[serde(default)]
    pub timeout_s: Option<u64>,
    /// Optional nested `CascadePack` path for `self_recurse` tools (legacy alias for `node_pack`).
    #[serde(default)]
    pub cascade_pack: Option<String>,
    /// Unified nested subgraph pack path (`CascadePack | RouterPack | DomainPackSpec | DagPack`).
    #[serde(default)]
    pub node_pack: Option<String>,
    /// Optional list of tool IDs that must execute before this tool unlocks.
    #[serde(default)]
    pub requires_tools: Vec<String>,
    /// Optional minimum number of executed tools before this tool unlocks.
    #[serde(default)]
    pub min_prior_tools: usize,
    /// Optional `thinking_level` override for `frontier_llm` tools.
    #[serde(default)]
    pub thinking_level: Option<String>,
    /// Optional per-tool model override for `frontier_llm` (e.g. `claude-sonnet-4-5`, `gpt-4.1`, `ollama/llama3.3`).
    #[serde(default)]
    pub model: Option<String>,
    /// Optional per-tool LLM backend override: `"gemini"`, `"openai"`, or `"anthropic"`.
    #[serde(default)]
    pub llm_provider: Option<String>,
    /// A2A protocol mode: `"auto"` (default, tries v1.0 then legacy v0.3), `"v1"`, or `"legacy"`.
    #[serde(default)]
    pub a2a_mode: Option<String>,
    /// Optional A2A `contextId` mapped by ADK to a multi-turn session ID.
    #[serde(default)]
    pub a2a_context_id: Option<String>,
    /// Stage-2 precondition inputs verified to be grounded in Lane 1/Lane 2 before dispatch.
    #[serde(default)]
    pub required_inputs: Vec<RequiredInputSpec>,
    /// Optional holistic single-call cardinality & domain-fit check in Stage 2 (default `false`;
    /// prefer atomic `required_inputs` checks, which avoided false abstentions on BFCL v4 Live).
    #[serde(default)]
    pub verify_exact_fit: bool,
    /// Optional per-tool override for Stage-2 precondition threshold (0..1).
    #[serde(default)]
    pub precondition_threshold: Option<f64>,
    /// The tool that undoes this one. Used by `[search]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<String>,
    /// Yes/no question for `[search]`: would this tool work in the current state?
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub works_if: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterPack {
    pub name: String,
    pub goal: String,
    #[serde(default = "default_decision_model")]
    pub decision_model: String,
    #[serde(default = "default_frontier_model")]
    pub frontier_model: String,
    /// Optional default frontier provider override: `"gemini"`, `"openai"`, or `"anthropic"`.
    #[serde(default)]
    pub frontier_provider: Option<String>,
    /// Optional default frontier endpoint URL (e.g. `http://localhost:11434/v1`).
    #[serde(default)]
    pub frontier_url: Option<String>,
    /// Optional env var name holding the frontier API key.
    #[serde(default)]
    pub frontier_auth_env: Option<String>,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default = "default_budget")]
    pub budget: f64,
    #[serde(default)]
    pub allow_mutating: bool,
    #[serde(default = "default_th_stop")]
    pub th_stop: f64,
    /// Max recursion depth when invoking nested `NodeRef` subgraphs via `self_recurse`.
    #[serde(default = "default_depth")]
    pub max_recurse_depth: usize,
    /// Run independent `idempotent && !mutating` tools concurrently in VoI waves when enabled.
    #[serde(default)]
    pub parallel_wave: bool,
    /// Minimum probability from `__next_tool__` for a secondary tool to join a parallel wave.
    #[serde(default = "default_wave_min_prob")]
    pub wave_min_prob: f64,
    /// Maximum tools executed concurrently in one speculative read-only wave.
    #[serde(default = "default_max_wave_size")]
    pub max_wave_size: usize,
    /// Default threshold for Stage-2 required-input / exact-fit verification.
    #[serde(default = "default_half")]
    pub precondition_threshold: f64,
    /// Behavior when Stage-2 preconditions fail: `"escalate_human"` (default) or `"block"`.
    #[serde(default = "default_precond_action")]
    pub precondition_on_missing: String,
    /// Dynamically definable lifecycle hooks (`pre_tool_call`, `on_permission_request`,
    /// `post_tool_call`, `pre_stop`, `on_step`).
    #[serde(default)]
    pub hooks: Vec<crate::hooks::HookSpec>,
    /// Send only the newest N tool results and tool names with a routing decision. The input
    /// counts as one result. The ledger and the session log still keep everything. Unset sends it all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_window: Option<usize>,
    /// Let the harness remember what was tried and backtrack, instead of asking a model to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<crate::search::SearchSpec>,
    pub tools: Vec<ToolSpec>,
}

/// Asymmetric calibrated gate policy + 3-way VoI thresholds for `RecursiveDecisionEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatePolicy {
    #[serde(default = "default_aff")]
    pub affirmed_threshold: f64,
    #[serde(default = "default_neg")]
    pub negated_threshold: f64,
    #[serde(default = "default_cat")]
    pub cat_doc_threshold: f64,
    #[serde(default = "default_ind_hi")]
    pub indicator_high: f64,
    #[serde(default = "default_ind_lo")]
    pub indicator_low: f64,
    #[serde(default = "default_depth")]
    pub max_tree_depth: usize,
    #[serde(default = "default_ev_hops")]
    pub max_evidence_hops: usize,
    #[serde(default = "default_true")]
    pub parent_gates_child_axes: bool,
}

impl Default for GatePolicy {
    fn default() -> Self {
        Self {
            affirmed_threshold: default_aff(),
            negated_threshold: default_neg(),
            cat_doc_threshold: default_cat(),
            indicator_high: default_ind_hi(),
            indicator_low: default_ind_lo(),
            max_tree_depth: default_depth(),
            max_evidence_hops: default_ev_hops(),
            parent_gates_child_axes: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisSpec {
    pub id: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub options: BTreeMap<String, String>,
    #[serde(default)]
    pub is_binary: bool,
    #[serde(default)]
    pub is_child_axis: bool,
    #[serde(default)]
    pub affirmed_prompt: Option<String>,
    #[serde(default)]
    pub negated_prompt: Option<String>,
    #[serde(default)]
    pub is_documented_prompt: Option<String>,
    #[serde(default)]
    pub extract_prompt: Option<String>,
    #[serde(default)]
    pub indicator_prompts: BTreeMap<String, String>,
    #[serde(default = "default_max_agg")]
    pub indicator_aggregator: String,
}

/// Declarative rule expanding child axes when ALL `when` key=value conditions hold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpansionRule {
    pub when: BTreeMap<String, String>,
    #[serde(default)]
    pub open_axes: Vec<String>,
    #[serde(default)]
    pub emit_codes: Vec<String>,
}

/// Declarative recursive domain pack (TOML/JSON) runnable with zero Python or Rust glue!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainPackSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_decision_model")]
    pub model: String,
    #[serde(default)]
    pub policy: GatePolicy,
    pub root_axes: Vec<String>,
    pub axes: Vec<AxisSpec>,
    #[serde(default)]
    pub rules: Vec<ExpansionRule>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, Vec<String>>,
}

impl CascadePack {
    /// The same pack with only the named checks, or an error naming one it does not have.
    pub fn only(&self, keys: &[String]) -> Result<CascadePack, String> {
        if let Some(k) = keys.iter().find(|k| !self.checks.iter().any(|c| c.key() == k.as_str())) {
            return Err(format!("pack '{}' has no check '{k}'", self.name));
        }
        let mut pack = self.clone();
        pack.checks.retain(|c| keys.iter().any(|k| k == c.key()));
        pack.config.min_confidence.retain(|k, _| keys.contains(k));
        Ok(pack)
    }
}

/// Parse TOML or JSON by file extension (defaults to TOML if ambiguous).
pub fn parse_pack<T: for<'de> Deserialize<'de>>(content: &str, hint_ext: &str) -> Result<T, String> {
    if hint_ext.eq_ignore_ascii_case("json") || content.trim_start().starts_with('{') {
        serde_json::from_str(content).map_err(|e| format!("JSON parse error: {e}"))
    } else {
        toml::from_str(content).map_err(|e| format!("TOML parse error: {e}"))
    }
}

fn default_true() -> bool { true }
fn default_half() -> f64 { 0.50 }
fn default_fact_yes() -> f64 { 0.80 }
fn default_fact_no() -> f64 { 0.20 }
fn default_one() -> f64 { 1.0 }
fn default_th_pos() -> f64 { 0.40 }
fn default_th_neg() -> f64 { 0.70 }
fn default_orders() -> usize { 3 }
fn default_seed() -> u64 { 42 }
fn default_min_tension() -> f64 { 0.25 }
fn default_max_ne() -> f64 { 0.70 }
fn default_slice_min_chars() -> usize { 16_000 }
fn default_slice_threshold() -> f64 { 0.20 }
fn default_max_slice_chunks() -> usize { 6 }
fn default_neighbor_window() -> usize { 1 }
fn default_max_steps() -> usize { 6 }
fn default_budget() -> f64 { 100.0 }
fn default_th_stop() -> f64 { 0.85 }
fn default_aff() -> f64 { 0.85 }
fn default_neg() -> f64 { 0.65 }
fn default_cat() -> f64 { 0.65 }
fn default_ind_hi() -> f64 { 0.60 }
fn default_ind_lo() -> f64 { 0.15 }
fn default_depth() -> usize { 3 }
fn default_ev_hops() -> usize { 2 }
fn default_entailment() -> String { "entailment".into() }
fn default_contradiction() -> String { "contradiction".into() }
fn default_not_mentioned() -> String { "not_mentioned".into() }
fn default_decision_model() -> String { "gemini-decision-2".into() }
fn default_frontier_model() -> String { "gemini-4-helium".into() }
fn default_thinking_level() -> Option<String> { Some("low".into()) }
fn default_max_agg() -> String { "max".into() }
fn default_wave_min_prob() -> f64 { 0.20 }
fn default_max_wave_size() -> usize { 4 }
fn default_noul_esc_low() -> f64 { 0.25 }
fn default_noul_esc_high() -> f64 { 0.75 }
fn default_slice_per_check_k() -> usize { 3 }
fn default_slice_chunk_chars() -> usize { 1400 }
fn default_slice_overlap_chars() -> usize { 150 }
fn default_slice_max_q() -> usize { 40 }
fn default_precond_action() -> String { "escalate_human".into() }

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_required_inputs_from_json_schema() {
        let schema = json!({
            "type": "object",
            "required": ["origin", "date"],
            "properties": {
                "origin": { "type": "string", "description": "Departure city" },
                "date": { "type": "string", "description": "YYYY-MM-DD" },
                "class": { "type": "string", "description": "Optional cabin" }
            }
        });
        let reqs = required_inputs_from_json_schema(&schema);
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].name, "origin");
        assert!(reqs[0].description.contains("Departure city"));
        assert_eq!(reqs[1].name, "date");
    }
}
