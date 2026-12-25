use crate::facts::{validate_rules, FactRule};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Declarative spec for a single closed-set check inside `SharedContextCascade` or `decflow cascade`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CheckSpec {
    /// A yes/no question. The label is `yes` at or above `threshold`, else `no`.
    Noul {
        key: String,
        instructions: String,
        #[serde(default = "default_half")]
        threshold: f64,
    },
    /// Two yes/no questions that argue for opposite labels. `default_label` if neither holds.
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
    /// Pick one of several labels. `criteria` maps each label to its meaning.
    PermutedChoice {
        key: String,
        instructions: String,
        criteria: BTreeMap<String, String>,
        /// Ask with the labels in up to this many different orders and average the answers.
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
        /// In any order: rules that can fit the same facts must give the same label. If none fits,
        /// the check is escalated, unless `escalation_policy` says otherwise.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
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
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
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
    /// Texts up to this many bytes are read whole. In a longer one the decision model first finds
    /// the passages that bear on the checks, and only those are judged.
    #[serde(default = "default_read_bytes")]
    pub read_bytes: usize,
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
    /// Other wordings of the pack's checks, each with the key and the labels of the check it
    /// rewords. They are asked in the same call and vote. If they disagree the question is open to
    /// more than one reading, so the check is escalated, unless its `escalation_policy` is `never`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wordings: Vec<CheckSpec>,
}

/// Adaptive per-check rule controlling when a fast answer escalates to the frontier model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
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
            read_bytes: default_read_bytes(),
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
            wordings: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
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
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SlotSpec {
    /// `values` maps each allowed argument to its meaning.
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// Runs through its `transport`: a program, a bash line, an MCP tool or another agent.
    Tool,
    /// Runs another pack.
    SelfRecurse,
    /// The same as `tool`, but counted as an agent call.
    CodingAgent,
    /// Asks the large model.
    FrontierLlm,
    /// Ends the run. It also ends by itself once the goal is met or after `max_steps`.
    Stop,
    /// Ends the run and hands it to a person.
    EscalateHuman,
}

/// Unified downstream invocation transport behind the single closed-set `ToolSpec` contract.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolTransport {
    /// Direct `shell=false` binary receiving `decflow.delegate.v1` JSON on stdin (default).
    /// What it prints becomes evidence: plain text, or JSON with `evidence` and `resolved`.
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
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
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolSpec {
    pub id: String,
    pub description: String,
    pub kind: ToolKind,
    #[serde(default)]
    pub transport: ToolTransport,
    /// Taken from the pack's `budget`. A tool that costs more than is left is not offered.
    #[serde(default = "default_one")]
    pub cost: f64,
    /// Changes something outside decflow. Hidden unless the pack, `--allow-mutating` or your settings
    /// allow it.
    #[serde(default)]
    pub mutating: bool,
    /// Safe to run twice. If a session crashes during any other tool, `--resume` does not repeat it.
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
    /// Closed-set typed parameter slots extracted in the same batched decision call, passed as `args`.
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
    /// The pack that a `self_recurse` tool runs, of any kind. The path starts from the folder of the
    /// pack you run. Its answers become evidence.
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
    /// What the input must contain before this tool may run. This is only checked: the tool reads
    /// the value from the input itself.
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
    /// JSON Schema of the arguments. The large model fills them in from the goal and the evidence
    /// once this tool is chosen. Arguments that do not fit the schema stop the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouterPack {
    pub name: String,
    #[serde(default)]
    pub description: String,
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
    /// When a required input is missing, `"escalate_human"` (default) ends the run and `"block"` goes
    /// on without that tool.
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
    /// Keep the error of a failed tool as evidence and go on, instead of ending the run.
    #[serde(default)]
    pub continue_on_error: bool,
    /// Let the harness remember what was tried and backtrack, instead of asking a model to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<crate::search::SearchSpec>,
    pub tools: Vec<ToolSpec>,
}

/// Asymmetric calibrated gate policy + 3-way VoI thresholds for `RecursiveDecisionEngine`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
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

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AxisSpec {
    pub id: String,
    /// A note for the reader. Nothing uses it.
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub options: BTreeMap<String, String>,
    /// The answer is `yes` or `no`. If false, it is one of `options`.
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
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExpansionRule {
    pub when: BTreeMap<String, String>,
    #[serde(default)]
    pub open_axes: Vec<String>,
    #[serde(default)]
    pub emit_codes: Vec<String>,
}

/// Declarative recursive domain pack (TOML/JSON) runnable with zero Python or Rust glue!
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DomainPackSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_decision_model")]
    pub model: String,
    #[serde(default)]
    pub policy: GatePolicy,
    /// The axes to start with. Any other is only asked once a rule opens it.
    pub root_axes: Vec<String>,
    pub axes: Vec<AxisSpec>,
    #[serde(default)]
    pub rules: Vec<ExpansionRule>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, Vec<String>>,
}

/// Names must differ, and every name in `used` must be one of them.
pub(crate) fn check_names<'a>(mut names: impl Iterator<Item = &'a str>, mut used: impl Iterator<Item = &'a String>) -> Result<(), String> {
    let mut known = BTreeSet::new();
    if let Some(n) = names.find(|n| !known.insert(*n)) {
        return Err(format!("has two entries named '{n}'"));
    }
    match used.find(|u| !known.contains(u.as_str())) {
        Some(u) => Err(format!("refers to '{u}', which is not one of {known:?}")),
        None => Ok(()),
    }
}

/// Put named items in waves, so that each one comes after those it waits for.
pub(crate) fn waves<'a>(items: impl Iterator<Item = (&'a str, Vec<&'a String>)> + Clone) -> Result<Vec<Vec<String>>, String> {
    check_names(items.clone().map(|i| i.0), items.clone().flat_map(|i| i.1))?;
    let mut left: BTreeMap<&str, Vec<&String>> = items.collect();
    let mut waves = Vec::new();
    while !left.is_empty() {
        let ready = left.iter().filter(|(_, needs)| !needs.iter().any(|n| left.contains_key(n.as_str())));
        let wave: Vec<String> = ready.map(|(name, _)| name.to_string()).collect();
        if wave.is_empty() {
            return Err(format!("has a dependency cycle between {:?}", left.keys()));
        }
        left.retain(|name, _| !wave.iter().any(|w| w == name));
        waves.push(wave);
    }
    Ok(waves)
}

impl CascadeConfig {
    /// The checks that have settings of their own.
    pub(crate) fn check_keys(&self) -> impl Iterator<Item = &String> {
        self.min_confidence.keys().chain(self.escalation_policy.keys())
    }
}

impl ToolSpec {
    /// A read-only, idempotent tool with every other field unset.
    pub fn new(id: String, description: String, kind: ToolKind, transport: ToolTransport, cost: f64) -> Self {
        Self {
            id,
            description,
            kind,
            transport,
            cost,
            mutating: false,
            idempotent: true,
            repeatable: false,
            cmd: vec![],
            command: None,
            url: None,
            mcp_tool: None,
            mcp_args: None,
            mcp_mode: None,
            slots: BTreeMap::new(),
            cwd: None,
            auth_env: None,
            prompt: None,
            timeout_s: None,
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
            input_schema: None,
        }
    }

    /// The pack that a `self_recurse` tool runs.
    pub fn called_pack(&self) -> Option<&str> {
        self.node_pack.as_deref().or(self.cascade_pack.as_deref()).filter(|_| self.kind == ToolKind::SelfRecurse)
    }

    /// The field that this tool lacks and cannot run without, given the built-in transports.
    pub fn missing_field(&self) -> Option<&'static str> {
        let (no_cmd, no_url) = (self.cmd.is_empty(), self.url.is_none());
        match self.kind {
            ToolKind::SelfRecurse => self.called_pack().is_none().then_some("node_pack"),
            ToolKind::Tool | ToolKind::CodingAgent => match self.transport {
                ToolTransport::Subprocess | ToolTransport::Acp => no_cmd.then_some("cmd"),
                ToolTransport::Bash => self.command.is_none().then_some("command"),
                ToolTransport::A2a => no_url.then_some("url"),
                ToolTransport::Mcp => (no_cmd && no_url).then_some("cmd` or `url"),
            },
            _ => None,
        }
    }
}

impl RouterPack {
    pub fn validate(&self) -> Result<(), String> {
        waves(self.tools.iter().map(|t| (t.id.as_str(), t.requires_tools.iter().collect())))?;
        self.search.as_ref().map_or(Ok(()), |_| crate::search::Search::new(self).map(drop))
    }
}

impl DomainPackSpec {
    pub fn validate(&self) -> Result<(), String> {
        let rules = self.rules.iter().flat_map(|r| r.when.keys().chain(&r.open_axes));
        let dependencies = self.dependencies.iter().flat_map(|(axis, others)| others.iter().chain([axis]));
        check_names(self.axes.iter().map(|a| a.id.as_str()), self.root_axes.iter().chain(rules).chain(dependencies))
    }
}

impl CascadePack {
    pub fn validate(&self) -> Result<(), String> {
        self.checks.iter().chain(&self.config.wordings).try_for_each(CheckSpec::validate)?;
        check_names(self.checks.iter().map(CheckSpec::key), self.config.check_keys())?;
        let labels = |c: &CheckSpec| c.allowed_labels().into_iter().map(String::from).collect::<BTreeSet<_>>();
        match self.config.wordings.iter().find(|w| !self.checks.iter().any(|c| c.key() == w.key() && labels(c) == labels(w))) {
            Some(w) => Err(format!("has a wording for '{}', but no check with that key and those labels", w.key())),
            None => Ok(()),
        }
    }

    /// The same pack with only the named checks, or an error naming one it does not have.
    pub fn only(&self, keys: &[String]) -> Result<CascadePack, String> {
        if let Some(k) = keys.iter().find(|k| !self.checks.iter().any(|c| c.key() == k.as_str())) {
            return Err(format!("pack '{}' has no check '{k}'", self.name));
        }
        let mut pack = self.clone();
        pack.checks.retain(|c| keys.iter().any(|k| k == c.key()));
        pack.config.min_confidence.retain(|k, _| keys.contains(k));
        pack.config.escalation_policy.retain(|k, _| keys.contains(k));
        pack.config.wordings.retain(|w| keys.iter().any(|k| k == w.key()));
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
/// Under the 262,144 tokens that `gemini-decision-2` accepts, at 2.3 bytes a token or more.
fn default_read_bytes() -> usize { 600_000 }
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
