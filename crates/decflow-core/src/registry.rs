use crate::dag::DagPack;
use crate::hooks::{HookChain, HookHandler};
use crate::provider::{DecisionProvider, FrontierProvider, ProviderError, ToolExecutor};
use crate::session::SessionRecorder;
use crate::spec::{parse_pack, CascadePack, DomainPackSpec, RouterPack};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Unified typed subgraph reference for hierarchical recursion (`ToolKind::SelfRecurse`).
/// Any pack kind can invoke any other pack kind cleanly with depth limits, cycle detection,
/// budget carving, and distilled projection back to parent Lane 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "pack_kind", rename_all = "snake_case")]
pub enum NodeRef {
    Cascade(CascadePack),
    Router(RouterPack),
    Domain(DomainPackSpec),
    Dag(DagPack),
}

impl NodeRef {
    pub fn name(&self) -> &str {
        match self {
            NodeRef::Cascade(p) => &p.name,
            NodeRef::Router(p) => &p.name,
            NodeRef::Domain(p) => &p.name,
            NodeRef::Dag(p) => &p.name,
        }
    }

    pub fn kind_str(&self) -> &'static str {
        match self {
            NodeRef::Cascade(_) => "cascade",
            NodeRef::Router(_) => "router",
            NodeRef::Domain(_) => "domain",
            NodeRef::Dag(_) => "dag",
        }
    }
}

/// Auto-detect and parse any pack TOML/JSON into a `NodeRef`.
/// Supports explicit `pack_kind` tag OR structural inference (`tools` -> Router,
/// `nodes` -> Dag, `checks` -> Cascade, `axes` -> Domain).
pub fn parse_node_pack(content: &str, hint_ext: &str) -> Result<NodeRef, String> {
    if let Ok(tagged) = parse_pack::<NodeRef>(content, hint_ext) {
        return Ok(tagged);
    }
    let val: serde_json::Value = if hint_ext.eq_ignore_ascii_case("json")
        || content.trim_start().starts_with('{')
    {
        serde_json::from_str(content).map_err(|e| format!("JSON parse error: {e}"))?
    } else {
        toml::from_str(content).map_err(|e| format!("TOML parse error: {e}"))?
    };
    let obj = val.as_object().ok_or_else(|| "pack root must be an object/table".to_string())?;
    if obj.contains_key("tools") {
        parse_pack::<RouterPack>(content, hint_ext).map(NodeRef::Router)
    } else if obj.contains_key("nodes") {
        parse_pack::<DagPack>(content, hint_ext).map(NodeRef::Dag)
    } else if obj.contains_key("checks") {
        parse_pack::<CascadePack>(content, hint_ext).map(NodeRef::Cascade)
    } else if obj.contains_key("axes") {
        parse_pack::<DomainPackSpec>(content, hint_ext).map(NodeRef::Domain)
    } else {
        Err("unable to infer pack kind (expected one of: tools, nodes, checks, axes)".into())
    }
}

/// Extension point for loading nested `NodeRef` subgraphs (from disk, memory, or bundled assets).
pub trait NodeLoader {
    fn load_node(&self, path: &str) -> Result<NodeRef, ProviderError>;
}

/// Convenience adapter wrapping a `CascadePack` loader closure as a `NodeLoader`.
pub struct ClosureCascadeLoader<'a>(pub &'a dyn Fn(&str) -> Result<CascadePack, ProviderError>);

impl<'a> NodeLoader for ClosureCascadeLoader<'a> {
    fn load_node(&self, path: &str) -> Result<NodeRef, ProviderError> {
        (self.0)(path).map(NodeRef::Cascade)
    }
}

/// Modular bundle of runtime capabilities passed into router/subgraph execution.
/// Replaces wide positional argument lists and lets embedders swap any layer cleanly.
pub struct RuntimeContext<'a, 'r> {
    pub decision: &'a dyn DecisionProvider,
    pub frontier: &'a dyn FrontierProvider,
    pub executor: &'a dyn ToolExecutor,
    pub hooks: &'a HookChain,
    pub hook_handler: &'a dyn HookHandler,
    pub node_loader: &'a dyn NodeLoader,
    pub recorder: Option<&'a mut SessionRecorder<'r>>,
    pub session_id: String,
    pub depth: usize,
    pub active_packs: BTreeSet<String>,
}
