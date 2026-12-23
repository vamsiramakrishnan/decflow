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
        *self.1.borrow_mut() = r.input.text();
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
        assert!(o.answer().is_some());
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

const CONSENT: &str = r#"[[checks]]
kind = "composed"
key = "k"
instructions = "Which covenants does the promise cover?"
criteria = { all = "every covenant", some = "only named covenants" }
facts = { limited = "Is the promise limited to named clauses?", cut = "Is part of the sentence missing?" }
[[checks.rules]]
when = { limited = true }
label = "some"
[[checks.rules]]
when = { limited = false, cut = false }
label = "all"
"#;
fn consent(limited: f64, cut: f64, direct: &str) -> Fast {
    Fast::new(&[("k__fact_limited", limited), ("k__fact_cut", cut)], &[("k__direct", direct, 0.9)])
}

#[test]
fn a_composed_check_accepts_the_label_when_rules_and_direct_answer_agree() {
    let r = cascade(CONSENT, &consent(0.95, 0.5, "some"), &Large::new(""));
    let o = &r.outcomes["k"];
    assert_eq!((o.answer(), o.escalated), (Some("some"), false), "`cut` is unknown but cannot change the label");
    assert_eq!(r.telemetry.frontier_calls, 0);
    assert_eq!(o.scores["confidence"], 0.9);
}
#[test]
fn two_sure_answers_that_disagree_are_escalated() {
    let large = Large::new(r#"{"k":"some"}"#);
    let r = cascade(CONSENT, &consent(0.99, 0.01, "all"), &large);
    let o = &r.outcomes["k"];
    assert!(o.escalated);
    assert_eq!(o.escalation_reason.as_deref(), Some("the rules give `some`, the direct answer is `all`"));
    let seen = large.1.borrow();
    assert!(seen.contains("Is the promise limited to named clauses?") && seen.contains("Label `some` when limited is true."));
    assert!(!seen.contains("0.99") && !seen.contains("disagree"), "fast-tier scores reached a prompt: {seen}");
}
#[test]
fn use_rules_takes_the_rule_label_and_still_records_the_disagreement() {
    let pack = CONSENT.replace("key = \"k\"", "key = \"k\"\non_disagreement = \"use_rules\"");
    let r = cascade(&pack, &consent(0.99, 0.01, "all"), &Large::new(""));
    let o = &r.outcomes["k"];
    assert_eq!((o.answer(), o.escalated, o.scores["direct_agrees"]), (Some("some"), false, 0.0));
}
#[test]
fn an_undecided_or_skipped_fact_is_escalated_and_named() {
    for fast in [consent(0.5, 0.0, "all"), Fast::new(&[("k__fact_cut", 0.0)], &[("k__direct", "all", 0.9)])] {
        let r = cascade(CONSENT, &fast, &Large::new(r#"{"k":"all"}"#));
        assert_eq!(r.outcomes["k"].escalation_reason.as_deref(), Some("the label still depends on: limited"));
    }
    let r = cascade(CONSENT, &consent(0.0, 1.0, "all"), &Large::new("no answer"));
    assert_eq!(r.outcomes["k"].escalation_reason.as_deref(), Some("no rule covers these facts"));
    assert!(r.outcomes["k"].is_unresolved());
}
#[test]
fn a_broken_pack_is_rejected_before_any_model_call() {
    struct Never;
    impl DecisionProvider for Never {
        fn decide(&self, _: &DecisionRequest) -> Result<DecisionResponse, ProviderError> { panic!("called the model") }
    }
    let overlap = CONSENT.replace("limited = false, cut = false", "cut = true");
    let typo = format!("[config.min_confidence]\nkk = 0.9\n{YES_NO}");
    for (checks, why) in [(overlap.as_str(), "same facts"), (typo.as_str(), "refers to 'kk'")] {
        let pack: CascadePack = parse_pack(&format!("name='c'\n{checks}"), "toml").unwrap();
        let err = run_cascade(&pack, &mut ProvenanceLedger::new(), &Never, &Large::new("")).unwrap_err().to_string();
        assert!(err.contains(why), "{err}");
    }
}
#[test]
fn min_confidence_escalates_a_less_sure_answer() {
    for (min, escalated) in [(0.5, false), (0.95, true), (1.1, true)] {
        let checks = format!("[config.min_confidence]\nk = {min}\n{YES_NO}");
        let r = cascade(&checks, &Fast::new(&[("k", 0.95)], &[]), &Large::new(r#"{"k":"yes"}"#));
        assert_eq!(r.outcomes["k"].escalated, escalated, "min {min}");
    }
}
/// DAG nodes, each a yes/no check. `more` holds the node's other fields.
fn node(id: &str, more: &str) -> String {
    format!("[[nodes]]\nid='{id}'\n{more}\n[nodes.check]\nkind='noul'\nkey='{id}'\ninstructions='i'\n")
}
#[test]
fn a_dag_applies_escalation_settings_in_the_wave_that_has_the_check() {
    for setting in ["min_confidence]\nb = 1.1", "escalation_policy]\nb = {mode='always'}"] {
        let src = format!("name='d'\n[config.{setting}\n") + &node("a", "") + &node("b", "depends_on=['a']");
        let dag: DagPack = parse_pack(&src, "toml").unwrap();
        let fast = Fast::new(&[("a", 1.0), ("b", 1.0)], &[]);
        let r = run_dag(&dag, &mut ProvenanceLedger::new(), &fast, &Large::new(r#"{"b":"yes"}"#)).unwrap();
        assert_eq!((r.outcomes["a"].escalated, r.outcomes["b"].escalated), (false, true), "{setting}");
    }
}
#[test]
fn dag_nodes_may_share_a_check() {
    let shared = |id: &str, when: &str| node(id, &format!("when={{a='{when}'}}")).replace(&format!("key='{id}'"), "key='k'");
    for (when, outcomes, skipped) in [("yes", 3, 0), ("no", 2, 1)] {
        let dag: DagPack = parse_pack(&(String::from("name='d'\n") + &node("a", "") + &shared("b", "yes") + &shared("c", when)), "toml").unwrap();
        let r = run_dag(&dag, &mut ProvenanceLedger::new(), &Fast::new(&[("a", 1.0), ("k", 1.0)], &[]), &Large::new("")).unwrap();
        assert_eq!((r.outcomes.len(), r.skipped.len()), (outcomes, skipped), "c waits for {when}");
    }
}
#[test]
fn mistakes_in_a_pack_are_found_when_it_is_read() {
    let dag = |top: &str| format!("name='d'\n{top}\n{}", node("a", ""));
    for (pack, says) in [
        (dag("titel='x'"), "unknown field `titel`"),
        (dag("[config]\nmin_tensoin=1"), "unknown field `min_tensoin`"),
        (dag("") + "treshold=0.9", "unknown field `treshold`"),
        (dag("[config.min_confidence]\nb=0.9"), "refers to 'b'"),
        (dag("") + &node("b", "depends_on=['c']"), "refers to 'c'"),
        (dag("") + &node("b", "when={a='true'}"), r#"waits for a = 'true', but a is one of ["yes", "no"]"#),
        (dag("") + &node("a", ""), "two entries named 'a'"),
        (dag("") + &node("b", "depends_on=['c']") + &node("c", "depends_on=['b']"), r#"dependency cycle between ["b", "c"]"#),
        (dag("") + &node("b", "").replace("key='b'\ninstructions='i'", "key='a'\ninstructions='j'"), "two questions at once with the same key 'a'"),
        (format!("name='c'\n{CONSENT}unless = {{ cut = true }}"), "unknown field `unless`"),
        ("name='r'\ngoal='g'\n[[tools]]\nid='t'\ndescription='d'\nkind='tool'\nrequires_tools=['u']".into(), "refers to 'u'"),
        ("name='r'\ngoal='g'\n[[tools]]\nid='t'\ndescription='d'\nkind='tool'\nrequires_tools=['t']".into(), r#"dependency cycle between ["t"]"#),
        ("name='m'\nroot_axes=['x']\naxes=[]".into(), "refers to 'x'"),
        ("name='m'\nroot_axes=[]\naxes=[]\n[dependencies]\nx=[]".into(), "refers to 'x'"),
    ] {
        let error = parse_node_pack(&pack, "toml").err().unwrap_or_default();
        assert!(error.contains(says), "{pack}\ngave: {error}");
    }
}
