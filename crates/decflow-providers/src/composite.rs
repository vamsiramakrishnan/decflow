use crate::a2a::run_a2a_tool;
use crate::acp::run_acp_tool_with_context;
use crate::bash::run_bash_tool;
use crate::mcp::run_mcp_tool_pooled;
use crate::pool::StdioMcpPool;
use crate::subprocess::SubprocessExecutor;
use decflow_core::{
    DelegateEnvelope, ExecutionContext, HookChain, ProviderError, StaticHookHandler, ToolExecutor,
    ToolOutput, ToolSpec, ToolTransport,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::thread;

/// Extensible transport adapter trait — implement this and call `CompositeExecutor::register`
/// to add new protocols (e.g., gRPC, WASM tool plugins, SQL connectors) without touching core code.
pub trait TransportHandler: Send + Sync {
    fn call(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError>;
}

struct SubprocessHandler;
impl TransportHandler for SubprocessHandler {
    fn call(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        _ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        SubprocessExecutor.execute(tool, envelope)
    }
}

struct BashHandler;
impl TransportHandler for BashHandler {
    fn call(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        _ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        run_bash_tool(tool, envelope)
    }
}

struct McpHandler {
    pool: StdioMcpPool,
}
impl TransportHandler for McpHandler {
    fn call(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        _ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        run_mcp_tool_pooled(tool, envelope, Some(&self.pool))
    }
}

struct AcpHandler;
impl TransportHandler for AcpHandler {
    fn call(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        run_acp_tool_with_context(tool, envelope, ctx)
    }
}

struct A2aHandler;
impl TransportHandler for A2aHandler {
    fn call(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        _ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        run_a2a_tool(tool, envelope)
    }
}

fn transport_key(t: &ToolTransport) -> &'static str {
    match t {
        ToolTransport::Subprocess => "subprocess",
        ToolTransport::Bash => "bash",
        ToolTransport::Mcp => "mcp",
        ToolTransport::Acp => "acp",
        ToolTransport::A2a => "a2a",
    }
}

/// Extensible `ToolExecutor` backed by a `HashMap<String, Arc<dyn TransportHandler>>` registry,
/// a warm `StdioMcpPool`, and `std::thread::scope` parallel read-only wave execution!
#[derive(Clone)]
pub struct CompositeExecutor {
    handlers: HashMap<String, Arc<dyn TransportHandler>>,
    pool: StdioMcpPool,
}

impl Default for CompositeExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl CompositeExecutor {
    pub fn new() -> Self {
        let pool = StdioMcpPool::new();
        let mut handlers: HashMap<String, Arc<dyn TransportHandler>> = HashMap::new();
        handlers.insert("subprocess".into(), Arc::new(SubprocessHandler));
        handlers.insert("bash".into(), Arc::new(BashHandler));
        handlers.insert("mcp".into(), Arc::new(McpHandler { pool: pool.clone() }));
        handlers.insert("acp".into(), Arc::new(AcpHandler));
        handlers.insert("a2a".into(), Arc::new(A2aHandler));
        Self { handlers, pool }
    }

    /// Replace or register a custom transport handler cleanly without modifying core dispatch.
    pub fn register(mut self, key: impl Into<String>, handler: Arc<dyn TransportHandler>) -> Self {
        self.handlers.insert(key.into(), handler);
        self
    }

    pub fn mcp_pool(&self) -> &StdioMcpPool {
        &self.pool
    }
}

impl ToolExecutor for CompositeExecutor {
    fn execute(&self, tool: &ToolSpec, envelope: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
        self.execute_with_policy(tool, envelope, false)
    }

    fn execute_with_policy(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        allow_mutating: bool,
    ) -> Result<ToolOutput, ProviderError> {
        let empty = HookChain::default();
        let static_h = StaticHookHandler;
        let ctx = ExecutionContext {
            allow_mutating,
            execution_id: envelope.execution_id.as_deref().unwrap_or(""),
            hooks: &empty,
            hook_handler: &static_h,
        };
        self.execute_with_context(tool, envelope, &ctx)
    }

    fn execute_with_context(
        &self,
        tool: &ToolSpec,
        envelope: &DelegateEnvelope,
        ctx: &ExecutionContext<'_>,
    ) -> Result<ToolOutput, ProviderError> {
        if tool.mutating && !ctx.allow_mutating {
            return Err(ProviderError::Tool(
                tool.id.clone(),
                "blocked: mutating tool requires allow_mutating=true".into(),
            ));
        }
        let key = transport_key(&tool.transport);
        let handler = self.handlers.get(key).ok_or_else(|| {
            ProviderError::Tool(tool.id.clone(), format!("no transport handler registered for '{key}'"))
        })?;
        handler.call(tool, envelope, ctx)
    }

    /// Execute independent read-only wave tools concurrently using `std::thread::scope`!
    fn execute_batch(
        &self,
        items: &[(&ToolSpec, &DelegateEnvelope, String)],
        ctx_base: &ExecutionContext<'_>,
    ) -> Vec<Result<ToolOutput, ProviderError>> {
        if items.len() <= 1 {
            return items
                .iter()
                .map(|(t, e, eid)| {
                    let c = ExecutionContext {
                        allow_mutating: ctx_base.allow_mutating,
                        execution_id: eid,
                        hooks: ctx_base.hooks,
                        hook_handler: ctx_base.hook_handler,
                    };
                    self.execute_with_context(t, e, &c)
                })
                .collect();
        }
        thread::scope(|s| {
            let handles: Vec<_> = items
                .iter()
                .map(|(tool, env, exec_id)| {
                    s.spawn(move || {
                        let c = ExecutionContext {
                            allow_mutating: ctx_base.allow_mutating,
                            execution_id: exec_id,
                            hooks: ctx_base.hooks,
                            hook_handler: ctx_base.hook_handler,
                        };
                        self.execute_with_context(tool, env, &c)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(ProviderError::Tool("wave".into(), "parallel wave worker panicked".into()))
                    })
                })
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::{ProvenanceLedger, ToolKind};
    use std::collections::BTreeMap;

    struct CustomEchoHandler;
    impl TransportHandler for CustomEchoHandler {
        fn call(
            &self,
            tool: &ToolSpec,
            env: &DelegateEnvelope,
            _ctx: &ExecutionContext<'_>,
        ) -> Result<ToolOutput, ProviderError> {
            Ok(ToolOutput {
                evidence: Some(format!("custom:{}:{}", tool.id, env.execution_id.as_deref().unwrap_or(""))),
                images: Vec::new(),
                resolved: BTreeMap::new(),
            })
        }
    }

    #[test]
    fn transport_registry_allows_custom_override_and_parallel_batch() {
        let exec = CompositeExecutor::new().register("subprocess", Arc::new(CustomEchoHandler));
        let t1 = ToolSpec {
            id: "t1".into(),
            description: "".into(),
            kind: ToolKind::Tool,
            transport: ToolTransport::Subprocess,
            cost: 1.0,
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
        };
        let mut t2 = t1.clone();
        t2.id = "t2".into();
        let ledger = ProvenanceLedger::new();
        let e1 = ledger.delegate_envelope("d", "readonly", &BTreeMap::new()).with_execution_id("exec_1");
        let e2 = ledger.delegate_envelope("d", "readonly", &BTreeMap::new()).with_execution_id("exec_2");
        let hooks = HookChain::default();
        let sh = StaticHookHandler;
        let ctx = ExecutionContext { allow_mutating: false, execution_id: "", hooks: &hooks, hook_handler: &sh };
        let res = exec.execute_batch(&[(&t1, &e1, "exec_1".into()), (&t2, &e2, "exec_2".into())], &ctx);
        assert_eq!(res[0].as_ref().unwrap().evidence.as_deref(), Some("custom:t1:exec_1"));
        assert_eq!(res[1].as_ref().unwrap().evidence.as_deref(), Some("custom:t2:exec_2"));
    }
}
