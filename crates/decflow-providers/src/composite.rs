use crate::a2a::run_a2a_tool;
use crate::acp::run_acp_tool;
use crate::bash::run_bash_tool;
use crate::mcp::run_mcp_tool;
use crate::subprocess::SubprocessExecutor;
use decflow_core::{DelegateEnvelope, ProviderError, ToolExecutor, ToolOutput, ToolSpec, ToolTransport};

/// Unified `ToolExecutor` dispatching all 5 downstream transports through ONE interface:
///   - `Subprocess` (`shell=false` binary speaking `decflow.delegate.v1`)
///   - `Bash`       (local `/bin/bash -c` script)
///   - `Mcp`        (Model Context Protocol over stdio or HTTP; stateless 2026 & legacy 2025)
///   - `Acp`        (Agent Client Protocol bidirectional stdio JSON-RPC; permission-gated!)
///   - `A2a`        (Agent2Agent v1.0 HTTP JSON-RPC `message/send`)
#[derive(Debug, Default, Clone)]
pub struct CompositeExecutor;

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
        if tool.mutating && !allow_mutating {
            return Err(ProviderError::Tool(
                tool.id.clone(),
                "blocked: mutating tool requires allow_mutating=true".into(),
            ));
        }
        match tool.transport {
            ToolTransport::Subprocess => SubprocessExecutor.execute(tool, envelope),
            ToolTransport::Bash => run_bash_tool(tool, envelope),
            ToolTransport::Mcp => run_mcp_tool(tool, envelope),
            ToolTransport::Acp => run_acp_tool(tool, envelope, allow_mutating),
            ToolTransport::A2a => run_a2a_tool(tool, envelope),
        }
    }
}
