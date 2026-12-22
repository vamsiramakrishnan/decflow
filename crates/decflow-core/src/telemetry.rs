use serde::{Deserialize, Serialize};

/// Real token and estimated USD cost accounting (quarantined in Lane 3).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Telemetry {
    pub decision_calls: u64,
    pub frontier_calls: u64,
    pub tool_calls: u64,
    pub agent_calls: u64,
    pub decision_input_tokens: u64,
    pub frontier_input_tokens: u64,
    pub output_tokens: u64,
    pub thought_tokens: u64,
    pub cached_tokens: u64,
    pub est_usd: f64,
}

/// Raw usage fields returned by Decisions or Interactions REST APIs.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ApiUsage {
    #[serde(default)]
    pub total_input_tokens: u64,
    #[serde(default)]
    pub total_output_tokens: u64,
    #[serde(default)]
    pub total_thought_tokens: u64,
    #[serde(default)]
    pub total_cached_tokens: u64,
}

/// Per-model USD pricing per 1M tokens `(input_usd, output_and_thought_usd)`.
/// Defaults are conservative relative rates for Pareto tracking.
pub fn model_pricing(model: &str, is_decision: bool) -> (f64, f64) {
    if model.starts_with("ollama/") || model.starts_with("local/") {
        return (0.0, 0.0);
    }
    match model {
        "gemini-decision-2" | "gemini-decision-1" => (0.10, 0.00),
        "gemini-4-hydrogen" => (0.50, 2.50),
        "gemini-4-helium" => (1.00, 5.00),
        "gemini-4-neon" => (1.50, 7.50),
        "gemini-4-carbon" => (3.00, 15.00),
        _ if model.starts_with("claude-") => (3.00, 15.00),
        _ if model.starts_with("gpt-") || model.starts_with("o1") || model.starts_with("o3") || model.starts_with("o4") => (2.50, 10.00),
        _ if is_decision => (0.10, 0.00),
        _ => (1.00, 5.00),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CallCost {
    pub in_tokens: u64,
    pub out_tokens: u64,
    pub thought_tokens: u64,
    pub cached_tokens: u64,
    pub est_usd: f64,
}

impl Telemetry {
    pub fn record_decision(&mut self, model: &str, usage: &ApiUsage) -> CallCost {
        self.record(true, model, usage)
    }

    pub fn record_frontier(&mut self, model: &str, usage: &ApiUsage) -> CallCost {
        self.record(false, model, usage)
    }

    fn record(&mut self, is_decision: bool, model: &str, usage: &ApiUsage) -> CallCost {
        if is_decision {
            self.decision_calls += 1;
            self.decision_input_tokens += usage.total_input_tokens;
        } else {
            self.frontier_calls += 1;
            self.frontier_input_tokens += usage.total_input_tokens;
        }
        self.output_tokens += usage.total_output_tokens;
        self.thought_tokens += usage.total_thought_tokens;
        self.cached_tokens += usage.total_cached_tokens;

        let (in_rate, out_rate) = model_pricing(model, is_decision);
        let billable_out = usage.total_output_tokens + usage.total_thought_tokens;
        let cost = (usage.total_input_tokens as f64 * in_rate + billable_out as f64 * out_rate)
            / 1_000_000.0;
        self.est_usd += cost;

        CallCost {
            in_tokens: usage.total_input_tokens,
            out_tokens: usage.total_output_tokens,
            thought_tokens: usage.total_thought_tokens,
            cached_tokens: usage.total_cached_tokens,
            est_usd: (cost * 1_000_000.0).round() / 1_000_000.0,
        }
    }

    pub fn total_input_tokens(&self) -> u64 {
        self.decision_input_tokens + self.frontier_input_tokens
    }

    pub fn merge(&mut self, other: &Telemetry) {
        self.decision_calls += other.decision_calls;
        self.frontier_calls += other.frontier_calls;
        self.tool_calls += other.tool_calls;
        self.agent_calls += other.agent_calls;
        self.decision_input_tokens += other.decision_input_tokens;
        self.frontier_input_tokens += other.frontier_input_tokens;
        self.output_tokens += other.output_tokens;
        self.thought_tokens += other.thought_tokens;
        self.cached_tokens += other.cached_tokens;
        self.est_usd += other.est_usd;
    }

    pub fn rounded(&self) -> Self {
        let mut copy = self.clone();
        copy.est_usd = (copy.est_usd * 1_000_000.0).round() / 1_000_000.0;
        copy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accounts_thought_tokens_in_frontier_cost() {
        let mut tel = Telemetry::default();
        let d = tel.record_decision(
            "gemini-decision-2",
            &ApiUsage {
                total_input_tokens: 1000,
                ..Default::default()
            },
        );
        assert!((d.est_usd - 0.0001).abs() < 1e-9);
        let f = tel.record_frontier(
            "gemini-4-helium",
            &ApiUsage {
                total_input_tokens: 1000,
                total_output_tokens: 100,
                total_thought_tokens: 900,
                total_cached_tokens: 0,
            },
        );
        // 1000 * $1/1M + (100+900) * $5/1M = 0.001 + 0.005 = 0.006
        assert!((f.est_usd - 0.006).abs() < 1e-9);
        assert_eq!(tel.total_input_tokens(), 2000);
        assert!((tel.est_usd - 0.0061).abs() < 1e-9);
    }
}
