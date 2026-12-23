//! Memory for a router whose tools move between states and can be undone.
//!
//! A model asked "what next?" from a long history repeats itself. Here the harness remembers which
//! tools it tried from which state, and the model only judges the state in front of it. Its answers
//! put the untried tools in order. They never rule one out, so a wrong answer costs steps, not the goal.

use crate::spec::RouterPack;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Who answers a question about a new state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Judge {
    #[default]
    Decision,
    Frontier,
}

/// `[search]` section of a router pack. Every tool then needs `undo`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSpec {
    /// Key in a tool's `resolved` output: false if the tool did nothing. Missing means it worked.
    #[serde(default = "default_worked_key")]
    pub worked_key: String,
    /// Key in a tool's `resolved` output: true once the goal is reached. A decision model may not
    /// recognise that by itself. Unset leaves it to the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_key: Option<String>,
    /// Who judges which tools would work in a new state.
    #[serde(default)]
    pub works: Judge,
    /// Who judges which tool leads towards the goal.
    #[serde(default)]
    pub direction: Judge,
}

fn default_worked_key() -> String {
    "worked".into()
}

/// What the models said about one untried tool in one state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Outlook {
    /// Probability that the tool would work.
    pub works: f64,
    /// Probability that it is the best next step.
    pub best: f64,
}

/// A state is named by the tools that lead to it from the start, without the undone ones.
type State = Vec<String>;

#[derive(Debug, Clone, Default)]
pub struct Search {
    undo: BTreeMap<String, String>,
    here: State,
    untried: BTreeMap<State, BTreeMap<String, Outlook>>,
}

impl Search {
    pub fn new(pack: &RouterPack) -> Result<Self, String> {
        let mut undo = BTreeMap::new();
        for t in &pack.tools {
            let u = t.undo.clone().ok_or_else(|| format!("[search] needs `undo` on tool '{}'", t.id))?;
            if !t.repeatable {
                return Err(format!("[search] needs `repeatable = true` on tool '{}'", t.id));
            }
            if !t.slots.is_empty() {
                return Err(format!("[search] cannot fill the arguments of tool '{}'", t.id));
            }
            undo.insert(t.id.clone(), u);
        }
        for (t, u) in &undo {
            if undo.get(u) != Some(t) {
                return Err(format!("[search] tools '{t}' and '{u}' must name each other in `undo`"));
            }
        }
        Ok(Self { undo, ..Default::default() })
    }

    pub fn is_new_state(&self) -> bool {
        !self.untried.contains_key(&self.here)
    }

    /// The tool that leads back where the current state was reached from.
    pub fn way_back(&self) -> Option<&str> {
        self.here.last().map(|t| self.undo[t].as_str())
    }

    /// Store what the models said about the current state. The way back is not an untried tool.
    pub fn expand(&mut self, mut outlook: BTreeMap<String, Outlook>) {
        if let Some(back) = self.way_back() {
            outlook.remove(back);
        }
        self.untried.insert(self.here.clone(), outlook);
    }

    /// The next tool to run, or `None` if everything `allowed` was tried. Among tools that look
    /// like they work, the nearest comes first, then the one that looks best. The doubtful ones
    /// come after them, the likeliest first, weighed against the way there.
    pub fn next(&self, allowed: &dyn Fn(&str) -> bool) -> Option<String> {
        let mut top: Option<((bool, f64, f64), String)> = None;
        for (state, tools) in &self.untried {
            let shared = state.iter().zip(&self.here).take_while(|(a, b)| a == b).count();
            let back = self.here[shared..].iter().rev().map(|t| self.undo[t].clone());
            let route: Vec<String> = back.chain(state[shared..].iter().cloned()).collect();
            if !route.iter().all(|t| allowed(t)) {
                continue;
            }
            for (tool, o) in tools.iter().filter(|(t, _)| allowed(t)) {
                let steps = (route.len() + 1) as f64;
                let looks_open = o.works >= 0.5;
                let rank = (looks_open, if looks_open { -steps } else { o.works / steps }, o.best);
                if top.as_ref().is_none_or(|(r, _)| rank.partial_cmp(r) == Some(std::cmp::Ordering::Greater)) {
                    top = Some((rank, route.first().unwrap_or(tool).clone()));
                }
            }
        }
        top.map(|(_, tool)| tool)
    }

    /// Record that `tool` ran in the current state, and whether it did anything.
    pub fn record(&mut self, tool: &str, worked: bool) {
        if let Some(tools) = self.untried.get_mut(&self.here) {
            tools.remove(tool);
        }
        if !worked {
            return;
        }
        if self.way_back() == Some(tool) {
            self.here.pop();
        } else {
            self.here.push(tool.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn search() -> Search {
        let undo = [("up", "down"), ("down", "up"), ("left", "right"), ("right", "left")];
        Search { undo: undo.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(), ..Default::default() }
    }
    fn say(works: &[(&str, f64, f64)]) -> BTreeMap<String, Outlook> {
        works.iter().map(|(t, works, best)| (t.to_string(), Outlook { works: *works, best: *best })).collect()
    }

    #[test]
    fn backtracks_to_the_nearest_open_tool_before_doubting_a_closed_one() {
        let mut s = search();
        s.expand(say(&[("up", 0.9, 0.7), ("left", 0.8, 0.2), ("right", 0.1, 0.1)]));
        assert_eq!(s.next(&|_| true).as_deref(), Some("up"));
        s.record("up", true);
        assert!(s.is_new_state());
        s.expand(say(&[("up", 0.1, 0.9), ("down", 0.9, 0.0)]));
        assert_eq!(s.next(&|_| true).as_deref(), Some("down"), "go back for the open `left`");
        s.record("down", true);
        assert!(!s.is_new_state());
        assert_eq!(s.next(&|_| true).as_deref(), Some("left"));
        s.record("left", false);
        assert_eq!(s.next(&|_| true).as_deref(), Some("right"), "closed ones are tried last, not never");
        s.record("right", false);
        assert_eq!(s.next(&|_| true).as_deref(), Some("up"), "walk to the last untried tool");
        s.record("up", true);
        assert_eq!(s.next(&|_| true).as_deref(), Some("up"));
        s.record("up", false);
        assert_eq!(s.next(&|_| true), None);
    }

    #[test]
    fn a_tool_that_failed_is_not_repeated_in_the_same_state() {
        let mut s = search();
        s.expand(say(&[("up", 0.9, 0.9), ("left", 0.2, 0.0)]));
        s.record("up", false);
        assert_eq!(s.next(&|_| true).as_deref(), Some("left"));
    }
}
