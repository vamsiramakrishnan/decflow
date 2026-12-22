pub mod cascade;
pub mod chunker;
pub mod engine;
pub mod eval;
pub mod ledger;
pub mod math;
pub mod provider;
pub mod router;
pub mod session;
pub mod spec;
pub mod telemetry;

pub use cascade::{run_cascade, CascadeResult, CheckOutcome};
pub use chunker::{chunk_evidence_items, select_neighbor_window, split_chunks};
pub use engine::{run_domain_pack, EngineResult};
pub use eval::{confusion_summary, paired_bootstrap_macro_f1, BootstrapResult, ConfusionSummary};
pub use ledger::{DelegateEnvelope, EvidenceItem, ProvenanceLedger, DELEGATE_PROTOCOL, UNABLE_TO_DETERMINE};
pub use math::{binary_normalized_entropy, normalized_entropy, permute_criteria, resolve_bipolar, top_margin, BipolarOutcome};
pub use provider::{
    DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, DecisionResponse,
    FrontierProvider, FrontierRequest, FrontierResponse, ProviderError, ToolExecutor, ToolOutput,
};
pub use router::{replay_router, run_router, run_router_with_resume, RouterResult, RouterStep};
pub use session::{MemorySessionStore, SessionEvent, SessionRecorder, SessionStore};
pub use spec::{
    parse_pack, AxisSpec, CascadeConfig, CascadePack, CheckSpec, DomainPackSpec, ExpansionRule,
    GatePolicy, RouterPack, ToolKind, ToolSpec, ToolTransport,
};
pub use telemetry::{model_pricing, ApiUsage, CallCost, Telemetry};
