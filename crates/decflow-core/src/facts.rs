//! Rules over yes/no facts, used by `CheckSpec::Composed`.
//!
//! A fact is true, false or unknown. Probabilities are never combined, because answers read
//! from the same text are not independent. A rule set is settled when every way of filling in
//! the unknown facts gives the same label.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Rules are checked against every combination of facts, so their number is capped.
pub const MAX_FACTS: usize = 12;

/// Gives `label` when every listed fact has the listed value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FactRule {
    pub when: BTreeMap<String, bool>,
    pub label: String,
}

/// Fact values. A fact that is absent is unknown.
pub type Facts = BTreeMap<String, bool>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuleOutcome {
    /// One label, whatever the unknown facts turn out to be.
    Settled(String),
    /// These unknown facts could still change the label.
    Open(Vec<String>),
    /// No rule covers these facts.
    Uncovered,
}

/// The labels of every rule that holds when all facts are known.
fn labels_for<'r>(rules: &'r [FactRule], facts: &Facts) -> BTreeSet<&'r str> {
    rules
        .iter()
        .filter(|r| r.when.iter().all(|(f, want)| facts.get(f) == Some(want)))
        .map(|r| r.label.as_str())
        .collect()
}

/// Every way of filling in `names`, on top of `known`.
fn completions<'a>(names: &'a [String], known: &'a Facts) -> impl Iterator<Item = Facts> + 'a {
    (0..1usize << names.len()).map(move |bits| {
        let mut facts = known.clone();
        facts.extend(names.iter().enumerate().map(|(i, n)| (n.clone(), bits >> i & 1 == 1)));
        facts
    })
}

/// Apply `rules` (already validated) to the facts known so far.
pub fn apply_rules(rules: &[FactRule], known: &Facts) -> RuleOutcome {
    // Only rules that can still hold matter, and only the unknown facts they mention.
    let live: Vec<FactRule> = rules
        .iter()
        .filter(|r| r.when.iter().all(|(f, want)| known.get(f).is_none_or(|v| v == want)))
        .cloned()
        .collect();
    let unknown: Vec<String> = live
        .iter()
        .flat_map(|r| r.when.keys())
        .filter(|f| !known.contains_key(*f))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let label = |facts: &Facts| labels_for(&live, facts).into_iter().next().map(str::to_string);

    let mut results = completions(&unknown, known).map(|facts| label(&facts));
    let first = results.next().flatten();
    if results.all(|r| r == first) {
        return first.map_or(RuleOutcome::Uncovered, RuleOutcome::Settled);
    }
    // A fact matters if flipping it alone changes the result somewhere.
    let matters = |name: &String| {
        completions(&unknown, known).any(|facts| {
            let mut flipped = facts.clone();
            if let Some(v) = flipped.get_mut(name) {
                *v = !*v;
            }
            label(&facts) != label(&flipped)
        })
    };
    RuleOutcome::Open(unknown.iter().filter(|n| matters(n)).cloned().collect())
}

/// Reject rules that name an unknown fact or label, or that can give two labels at once.
pub fn validate_rules(rules: &[FactRule], facts: &BTreeSet<&str>, labels: &BTreeSet<&str>) -> Result<(), String> {
    if rules.is_empty() {
        return Err("needs at least one rule".into());
    }
    if facts.len() > MAX_FACTS {
        return Err(format!("has {} facts, and the limit is {MAX_FACTS}", facts.len()));
    }
    for r in rules {
        if r.when.is_empty() {
            return Err(format!("the rule for '{}' has no conditions", r.label));
        }
        if !labels.contains(r.label.as_str()) {
            return Err(format!("a rule gives '{}', which is not in criteria", r.label));
        }
        if let Some(f) = r.when.keys().find(|f| !facts.contains(f.as_str())) {
            return Err(format!("the rule for '{}' uses '{f}', which is not in facts", r.label));
        }
    }
    let names: Vec<String> = facts.iter().map(|f| f.to_string()).collect();
    for all in completions(&names, &Facts::new()) {
        let hit = labels_for(rules, &all);
        if hit.len() > 1 {
            let when: Vec<String> = all.iter().map(|(f, v)| format!("{f}={v}")).collect();
            return Err(format!("rules give {hit:?} for the same facts ({})", when.join(", ")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(when: &[(&str, bool)], label: &str) -> FactRule {
        FactRule { when: when.iter().map(|(f, v)| (f.to_string(), *v)).collect(), label: label.into() }
    }
    fn known(facts: &[(&str, bool)]) -> Facts {
        facts.iter().map(|(f, v)| (f.to_string(), *v)).collect()
    }
    fn settled(l: &str) -> RuleOutcome {
        RuleOutcome::Settled(l.into())
    }
    fn open(f: &[&str]) -> RuleOutcome {
        RuleOutcome::Open(f.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn an_unknown_fact_matters_only_if_it_can_change_the_label() {
        // covered if the clause applies and no exception does
        let rules = [
            rule(&[("applies", true), ("exception", false)], "covered"),
            rule(&[("applies", false)], "not_covered"),
            rule(&[("exception", true), ("applies", true)], "not_covered"),
        ];
        assert_eq!(apply_rules(&rules, &known(&[("applies", true), ("exception", false)])), settled("covered"));
        assert_eq!(apply_rules(&rules, &known(&[("applies", false)])), settled("not_covered"));
        // `applies` is unknown, but both of its values give the same label here.
        assert_eq!(apply_rules(&rules, &known(&[("exception", true)])), settled("not_covered"));
        assert_eq!(apply_rules(&rules, &known(&[("applies", true)])), open(&["exception"]));
        assert_eq!(apply_rules(&rules, &known(&[])), open(&["applies", "exception"]));
    }

    #[test]
    fn facts_no_rule_covers_are_reported_and_not_guessed() {
        let rules = [rule(&[("a", true), ("b", true)], "x"), rule(&[("a", false), ("b", false)], "y")];
        assert_eq!(apply_rules(&rules, &known(&[("a", true), ("b", false)])), RuleOutcome::Uncovered);
        assert_eq!(apply_rules(&rules, &known(&[("a", true)])), open(&["b"]));
    }

    #[test]
    fn irrelevant_unknown_facts_are_not_listed() {
        let rules = [
            rule(&[("a", true)], "x"),
            rule(&[("a", false), ("c", true)], "y"),
            rule(&[("a", false), ("c", false)], "y"),
        ];
        assert_eq!(apply_rules(&rules, &known(&[])), open(&["a"]));
    }

    #[test]
    fn bad_rules_are_rejected_before_any_model_call() {
        let facts = BTreeSet::from(["a", "b"]);
        let labels = BTreeSet::from(["x", "y"]);
        let err = |rules: &[FactRule]| validate_rules(rules, &facts, &labels).unwrap_err();
        assert!(err(&[]).contains("at least one rule"));
        assert!(err(&[rule(&[], "x")]).contains("no conditions"));
        assert!(err(&[rule(&[("a", true)], "z")]).contains("not in criteria"));
        assert!(err(&[rule(&[("zz", true)], "x")]).contains("not in facts"));
        assert!(err(&[rule(&[("a", true)], "x"), rule(&[("b", true)], "y")]).contains("same facts"));
        validate_rules(&[rule(&[("a", true)], "x"), rule(&[("a", false)], "y")], &facts, &labels).unwrap();
    }
}
