//! What a cascade does with the answers it gets, and what the frontier is shown.
use decflow_core::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Answers by question id. A question with no entry gets no answer.
struct Fast(BTreeMap<String, DecisionAnswer>);
impl Fast {
    fn new(nouls: &[(&str, f64)], choices: &[(&str, &str, f64)]) -> Self {
        let mut m = BTreeMap::new();
        for (id, p) in nouls {
            m.insert(id.to_string(), DecisionAnswer::Noul { noul: *p, confidence: 0.9 });
        }
        for (id, label, p) in choices {
            let probabilities = BTreeMap::from([(label.to_string(), *p)]);
            m.insert(id.to_string(), DecisionAnswer::Choice { choice: label.to_string(), confidence: *p, probabilities });
        }
        Fast(m)
    }
}
impl DecisionProvider for Fast {
    fn decide(&self, r: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        let answers = self.0.iter().filter(|(k, _)| r.questions.contains_key(*k)).map(|(k, v)| (k.clone(), v.clone())).collect();
        Ok(DecisionResponse { answers, usage: ApiUsage::default() })
    }
}
/// Gives one reply and keeps the prompt.
struct Large(&'static str, RefCell<String>);
impl Large {
    fn new(reply: &'static str) -> Self {
        Large(reply, RefCell::default())
    }
}
impl FrontierProvider for Large {
    fn generate(&self, r: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        *self.1.borrow_mut() = r.input.clone();
        Ok(FrontierResponse { text: self.0.into(), usage: ApiUsage::default(), model: "m".into() })
    }
}
fn cascade(checks: &str, fast: &Fast, large: &Large) -> CascadeResult {
    let pack: CascadePack = parse_pack(&format!("name='c'\n{checks}"), "toml").unwrap();
    run_cascade(&pack, &mut ProvenanceLedger::new(), fast, large).unwrap()
}
const YES_NO: &str = "[[checks]]\nkind='noul'\nkey='k'\ninstructions='i'\n";
const CHOICE: &str = "[[checks]]\nkind='permuted_choice'\nkey='k'\ninstructions='pick'\nn_orders=1\ncriteria={a='first meaning',b='second meaning'}\n";
const BIPOLAR: &str = "[[checks]]\nkind='bipolar'\nkey='k'\npos_instructions='p?'\nneg_instructions='n?'\n";

#[test]
fn a_skipped_question_is_escalated_not_read_as_no() {
    let half = Fast::new(&[("k__pos", 0.99)], &[]);
    let none = Fast::new(&[], &[]);
    for (checks, fast, reply) in [
        (YES_NO, &none, r#"{"k":"yes"}"#),
        (BIPOLAR, &none, r#"{"k":"entailment"}"#),
        (BIPOLAR, &half, r#"{"k":"entailment"}"#),
        (CHOICE, &none, r#"{"k":"b"}"#),
    ] {
        let r = cascade(checks, fast, &Large::new(reply));
        let o = &r.outcomes["k"];
        assert!(o.escalated, "{checks}");
        assert_eq!(o.fast_value, UNRESOLVED);
        assert!(o.escalation_reason.as_ref().unwrap().contains("no usable answer"));
        assert_eq!(o.answer().is_some(), true);
    }
}
#[test]
fn a_fast_label_outside_the_pack_is_escalated() {
    let r = cascade(CHOICE, &Fast::new(&[], &[("k__p0", "zebra", 0.99)]), &Large::new(r#"{"k":"a"}"#));
    assert!(r.outcomes["k"].escalated);
    assert_eq!(r.outcomes["k"].final_value, "a");
}
#[test]
fn every_kind_of_check_reports_confidence_on_the_same_scale() {
    let sure = Fast::new(&[("k", 1.0), ("k__pos", 1.0), ("k__neg", 0.0)], &[("k__p0", "a", 1.0)]);
    for checks in [YES_NO, BIPOLAR, CHOICE] {
        let r = cascade(checks, &sure, &Large::new(""));
        assert!(!r.outcomes["k"].escalated);
        assert_eq!(r.outcomes["k"].scores["confidence"], 1.0, "{checks}");
    }
}
#[test]
fn the_frontier_sees_the_whole_question_and_what_each_label_means() {
    let long = format!("{} END_OF_QUESTION", "word ".repeat(100));
    let unsure = Fast::new(&[("k", 0.5)], &[("k__p0", "a", 0.0)]);
    let large = Large::new(r#"{"k":"a"}"#);
    cascade(&CHOICE.replace("'pick'", &format!("'{long}'")), &unsure, &large);
    let seen = large.1.borrow().clone();
    assert!(seen.contains("END_OF_QUESTION"), "instructions were cut short");
    assert!(seen.contains("first meaning") && seen.contains("second meaning"), "labels had no meaning");
    let large = Large::new(r#"{"k":"yes"}"#);
    cascade(&YES_NO.replace("'i'", &format!("'{long}'")), &unsure, &large);
    assert!(large.1.borrow().contains("END_OF_QUESTION"));
}
