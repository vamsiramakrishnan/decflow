//! Each test states a guarantee the harness should hold. A failure is a reproduced bug.
use decflow_core::*;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Picks tools by probability; answers every required-input check with 0.0 (missing).
struct Dec {
    probs: Vec<(&'static str, f64)>,
    inputs: RefCell<Vec<String>>,
    questions: RefCell<Vec<Value>>,
}
impl Dec {
    fn new(p: &[(&'static str, f64)]) -> Self {
        Dec { probs: p.to_vec(), inputs: RefCell::default(), questions: RefCell::default() }
    }
}
impl DecisionProvider for Dec {
    fn decide(&self, r: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        self.inputs.borrow_mut().push(r.input.clone());
        self.questions.borrow_mut().push(serde_json::to_value(&r.questions).unwrap());
        let mut answers = BTreeMap::new();
        for (k, q) in &r.questions {
            let a = match q {
                DecisionQuestion::Choice { criteria, .. } => {
                    let c = self.probs.iter().find(|(t, _)| criteria.contains_key(*t)).map(|x| x.0).unwrap_or("stop");
                    DecisionAnswer::Choice {
                        choice: c.into(),
                        confidence: 0.9,
                        probabilities: self.probs.iter().map(|(t, p)| (t.to_string(), *p)).collect(),
                    }
                }
                _ => DecisionAnswer::Noul { noul: if k == "uncertain" { 0.5 } else { 0.0 }, confidence: 0.9 },
            };
            answers.insert(k.clone(), a);
        }
        Ok(DecisionResponse { answers, usage: ApiUsage::default() })
    }
}
struct Front(&'static str);
impl FrontierProvider for Front {
    fn generate(&self, _: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        Ok(FrontierResponse { text: self.0.into(), usage: ApiUsage::default(), model: "m".into() })
    }
}
#[derive(Default)]
struct Exec { ran: RefCell<Vec<(String, String)>>, fail: bool, out: &'static str }
impl ToolExecutor for Exec {
    fn execute(&self, t: &ToolSpec, e: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
        self.ran.borrow_mut().push((t.id.clone(), e.execution_id.clone().unwrap_or_default()));
        if self.fail { return Err(ProviderError::Transport("killed after side effect".into())); }
        Ok(ToolOutput { evidence: Some(self.out.into()), resolved: BTreeMap::new() })
    }
}
fn pack(extra: &str, tools: &str) -> RouterPack {
    parse_pack(&format!("name='p'\ngoal='g'\n{extra}\n{tools}"), "toml").unwrap()
}
fn tool(id: &str, more: &str) -> String {
    format!("[[tools]]\nid='{id}'\ndescription='{id}'\nkind='tool'\n{more}\n")
}
fn run(p: &RouterPack, l: &mut ProvenanceLedger, d: &Dec, x: &Exec, ev: &[SessionEvent], s: &mut MemorySessionStore)
    -> Result<RouterResult, ProviderError> {
    let mut rec = SessionRecorder::new("sess", s).unwrap();
    run_router_with_resume(p, "id", l, d, &Front("{}"), x, &|_| unreachable!(), ev, Some(&mut rec))
}
const REQ: &str = "[[tools.required_inputs]]\nname='date'\n";

#[test]
fn control_single_tool_with_missing_input_is_blocked() {
    let p = pack("", &tool("a", REQ));
    let x = Exec::default();
    run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("a", 0.9)]), &x, &[], &mut Default::default()).unwrap();
    assert!(x.ran.borrow().is_empty());
}
#[test]
fn parallel_wave_enforces_required_inputs() {
    let p = pack("parallel_wave=true", &(tool("a", REQ) + &tool("b", REQ)));
    let x = Exec::default();
    run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("a", 0.5), ("b", 0.4)]), &x, &[], &mut Default::default()).unwrap();
    assert!(x.ran.borrow().is_empty(), "ran with missing inputs: {:?}", x.ran.borrow());
}
#[test]
fn pre_stop_override_enforces_required_inputs() {
    let hook = "\n[[hooks]]\nid='h'\non=['pre_stop']\nbackend={type='deny'}\n";
    let p = pack("max_steps=1", &(tool("a", REQ) + hook));
    let x = Exec::default();
    run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("stop", 0.6), ("a", 0.4)]), &x, &[], &mut Default::default()).unwrap();
    assert!(x.ran.borrow().is_empty(), "ran with missing inputs: {:?}", x.ran.borrow());
}
/// Runs `p` with every required input missing; returns (result, tools that ran).
fn run_missing(p: &RouterPack, probs: &[(&'static str, f64)]) -> (RouterResult, Vec<String>) {
    let x = Exec::default();
    let r = run(p, &mut ProvenanceLedger::new(), &Dec::new(probs), &x, &[], &mut Default::default()).unwrap();
    let ran = x.ran.borrow().iter().map(|r| r.0.clone()).collect();
    (r, ran)
}
const DENY_STOP: &str = "\n[[hooks]]\nid='h'\non=['pre_stop']\nbackend={type='deny'}\n";
#[test]
fn escalate_human_policy_stops_the_whole_wave_before_anything_runs() {
    let p = pack("parallel_wave=true", &(tool("a", "") + &tool("b", REQ) + &tool("c", "")));
    let (r, ran) = run_missing(&p, &[("a", 0.5), ("b", 0.3), ("c", 0.2)]);
    assert!(ran.is_empty(), "{ran:?}");
    assert_eq!(r.escalated, ["b:missing_preconditions(date)"]);
}
#[test]
fn block_policy_drops_only_the_wave_member_with_missing_inputs() {
    let p = pack("parallel_wave=true\nprecondition_on_missing='block'", &(tool("a", "") + &tool("b", REQ) + &tool("c", "")));
    let (r, ran) = run_missing(&p, &[("a", 0.5), ("b", 0.3), ("c", 0.2)]);
    assert_eq!(ran, ["a", "c"]);
    assert!(r.escalated.is_empty());
}
#[test]
fn pre_stop_override_honours_both_missing_input_policies() {
    let tools = tool("a", REQ) + &tool("b", "") + DENY_STOP;
    let probs = [("stop", 0.6), ("a", 0.3), ("b", 0.1)];
    let (r, ran) = run_missing(&pack("", &tools), &probs);
    assert!(ran.is_empty(), "{ran:?}");
    assert_eq!(r.escalated, ["a:missing_preconditions(date)"]);
    let (r, ran) = run_missing(&pack("precondition_on_missing='block'", &tools), &probs);
    assert_eq!(ran, ["b"]);
    assert!(r.escalated.is_empty());
}
