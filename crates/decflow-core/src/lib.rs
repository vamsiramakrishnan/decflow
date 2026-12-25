pub mod cascade;
pub mod chunker;
pub mod config;
pub mod dag;
pub mod engine;
pub mod eval;
pub mod facts;
pub mod hash;
pub mod hooks;
pub mod input;
pub mod ledger;
pub mod locate;
pub mod math;
pub mod provider;
pub mod refine;
pub mod registry;
pub mod router;
pub mod search;
pub mod session;
pub mod sharpen;
pub mod spec;
pub mod telemetry;

pub use cascade::{run_cascade, CascadeResult, CheckOutcome, UNRESOLVED};
pub use chunker::{
    chunk_evidence_items_overlap, group_chunks_balanced,
    select_neighbor_window, split_chunks, split_chunks_with_overlap,
};
pub use config::{
    build_pack_from_registries, resolve_config, validate_no_plaintext_secrets, A2aPeerRef,
    AcpHarnessRef, AgentsRegistryFile, ConfigOverrides, ConfigSource, DecflowSettings,
    McpRegistryFile, McpServerRef, ProjectConfig, ResolvedConfig, SourcedValue, WorkspaceSettings,
};
pub use dag::{compile_dag, run_dag, DagNode, DagPack, DagResult};
pub use engine::{run_domain_pack, EngineResult};
pub use eval::{
    calibrate_binary_thresholds, choose_escalation_policy, choose_min_confidence,
    choose_tension_threshold, confusion_summary, error_upper_bound, paired_bootstrap_macro_f1,
    sign_test_p, sweep_precondition_thresholds, BootstrapResult, CalibrationPoint,
    CalibrationReport, ConfusionSummary, PolicyChoice, PreconditionCurvePoint, ScoredDecision,
    TensionChoice, ThresholdChoice, TradeoffDecision,
};
pub use facts::{apply_rules, FactRule, Facts, RuleOutcome};
pub use hash::{compute_execution_id, sha256, sha256_hex};
pub use hooks::{
    glob_match, matches_outcome_predicate, HookAction, HookBackend, HookChain, HookContext,
    HookDecision, HookEventKind, HookFailMode, HookHandler, HookPolicyPack, HookSpec, HookVerdict,
    StaticHookHandler, HOOK_PROTOCOL,
};
pub use input::{ContentBlock, Media, Input};
pub use locate::{locate, Place};
pub use ledger::{
    DelegateEnvelope, EvidenceItem, EvidenceTrust, ProvenanceLedger, DELEGATE_PROTOCOL,
    UNABLE_TO_DETERMINE,
};
pub use math::{
    binary_normalized_entropy, normalized_entropy, permute_criteria, resolve_bipolar, round4, top_margin,
    BipolarOutcome,
};
pub use provider::{
    Criteria,
    DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, DecisionResponse,
    ExecutionContext, FrontierProvider, FrontierRequest, FrontierResponse, ProviderError,
    ToolExecutor, ToolOutput,
};
pub use sharpen::{best_reading, most_divisive, sharpen_prompt, Reading};
pub use refine::{judge, parse_proposals, refine_prompt, Example, Proposals, Verdict};
pub use registry::{pack_schema, parse_node_pack, ClosureCascadeLoader, NodeLoader, NodeRef, RuntimeContext};
pub use router::{
    fill_args,
    replay_router, replay_router_with_hooks, run_router, run_router_ctx, run_router_with_resume,
    RouterResult, RouterStep, ShadowHookEvent, ShadowReplayReport,
};
pub use search::{Judge, Outlook, Search, SearchSpec};
pub use session::{MemorySessionStore, SessionEvent, SessionRecorder, SessionStore};
pub use spec::{
    parse_pack, required_inputs_from_json_schema, AxisSpec, CascadeConfig, CascadePack, CheckSpec,
    DomainPackSpec, EscalationRule, ExpansionRule, GatePolicy, OnDisagreement, RequiredInputSpec,
    RouterPack, SlotSpec, ToolKind, ToolSpec, ToolTransport,
};
pub use telemetry::{model_pricing, ApiUsage, CallCost, Telemetry};
