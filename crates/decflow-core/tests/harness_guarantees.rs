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
#[test]
fn resume_after_crash_reuses_execution_id() {
    let p = pack("allow_mutating=true", &tool("pay", "mutating=true\nidempotent=false"));
    let mut s = MemorySessionStore::default();
    let x1 = Exec { fail: true, ..Default::default() };
    assert!(run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("pay", 0.9)]), &x1, &[], &mut s).is_err());
    let ev = s.load_all().unwrap();
    let x2 = Exec::default();
    run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("pay", 0.9)]), &x2, &ev, &mut s).unwrap();
    let (a, b) = (x1.ran.borrow().clone(), x2.ran.borrow().clone());
    assert!(b.is_empty() || a[0].1 == b[0].1, "non-idempotent tool re-ran under a new id: {a:?} -> {b:?}");
}
/// Session store that refuses to write one kind of event.
#[derive(Default)]
struct RefusingStore { refuse: &'static str, events: Vec<SessionEvent> }
impl SessionStore for RefusingStore {
    fn append(&mut self, e: &SessionEvent) -> Result<(), String> {
        if e.kind == self.refuse { return Err("disk full".into()); }
        self.events.push(e.clone());
        Ok(())
    }
    fn load_all(&self) -> Result<Vec<SessionEvent>, String> { Ok(self.events.clone()) }
}
fn kinds(s: &MemorySessionStore) -> Vec<String> {
    s.events().iter().map(|e| e.kind.clone()).collect()
}
#[test]
fn tool_started_is_logged_before_the_tool_runs() {
    let p = pack("allow_mutating=true", &tool("pay", "mutating=true\nidempotent=false"));
    let mut s = MemorySessionStore::default();
    let x = Exec { fail: true, ..Default::default() };
    assert!(run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("pay", 0.9)]), &x, &[], &mut s).is_err());
    assert_eq!(kinds(&s), ["router_step", "tool_started"]);
    let started = &s.events()[1].payload;
    assert_eq!(started["tool"], "pay");
    assert_eq!(started["execution_id"], json!(x.ran.borrow()[0].1));
    assert_eq!(started["idempotent"], false);
    assert!(started["args"].is_object());
}
#[test]
fn interrupted_non_idempotent_tool_escalates_on_every_resume() {
    let p = pack("allow_mutating=true", &(tool("pay", "mutating=true\nidempotent=false") + &tool("other", "")));
    let mut s = MemorySessionStore::default();
    let x1 = Exec { fail: true, ..Default::default() };
    assert!(run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("pay", 0.9)]), &x1, &[], &mut s).is_err());
    let id = x1.ran.borrow()[0].1.clone();
    for _ in 0..2 {
        let ev = s.load_all().unwrap();
        let x2 = Exec::default();
        let r = run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("other", 0.9)]), &x2, &ev, &mut s).unwrap();
        assert!(x2.ran.borrow().is_empty());
        assert_eq!(r.escalated, [format!("pay:interrupted({id})")]);
    }
    assert_eq!(kinds(&s).iter().filter(|k| *k == "resume_escalated").count(), 1);
    assert_eq!(replay_router("p", s.events()).escalated, [format!("pay:interrupted({id})")]);
}
#[test]
fn interrupted_idempotent_tool_reruns_once_with_the_same_execution_id() {
    let p = pack("allow_mutating=true", &tool("put", "mutating=true\nidempotent=true"));
    let mut s = MemorySessionStore::default();
    let x1 = Exec { fail: true, ..Default::default() };
    assert!(run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("put", 0.9)]), &x1, &[], &mut s).is_err());
    let ev = s.load_all().unwrap();
    let x2 = Exec::default();
    let r = run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("put", 0.9)]), &x2, &ev, &mut s).unwrap();
    assert_eq!(*x2.ran.borrow(), *x1.ran.borrow());
    assert_eq!(r.tool_path, ["put"]);
    let ev = s.load_all().unwrap();
    let x3 = Exec::default();
    run(&p, &mut ProvenanceLedger::new(), &Dec::new(&[("put", 0.9)]), &x3, &ev, &mut s).unwrap();
    assert!(x3.ran.borrow().is_empty(), "completed tool ran again: {:?}", x3.ran.borrow());
}
#[test]
fn interrupted_wave_reruns_only_unfinished_tools_with_the_same_ids() {
    /// Runs `a`, fails on `b`.
    #[derive(Default)]
    struct HalfWave(RefCell<Vec<(String, String)>>);
    impl ToolExecutor for HalfWave {
        fn execute(&self, t: &ToolSpec, e: &DelegateEnvelope) -> Result<ToolOutput, ProviderError> {
            self.0.borrow_mut().push((t.id.clone(), e.execution_id.clone().unwrap()));
            if t.id == "b" { return Err(ProviderError::Transport("killed".into())); }
            Ok(ToolOutput { evidence: Some("ok".into()), resolved: BTreeMap::new() })
        }
    }
    let p = pack("parallel_wave=true", &(tool("a", "") + &tool("b", "")));
    let d = Dec::new(&[("a", 0.5), ("b", 0.4)]);
    let mut s = MemorySessionStore::default();
    let x1 = HalfWave::default();
    {
        let mut rec = SessionRecorder::new("sess", &mut s).unwrap();
        let r = run_router_with_resume(&p, "id", &mut ProvenanceLedger::new(), &d, &Front("{}"), &x1, &|_| unreachable!(), &[], Some(&mut rec));
        assert!(r.is_err());
    }
    let ev = s.load_all().unwrap();
    let x2 = Exec::default();
    let r = run(&p, &mut ProvenanceLedger::new(), &d, &x2, &ev, &mut s).unwrap();
    assert_eq!(*x2.ran.borrow(), [x1.0.borrow()[1].clone()]);
    assert_eq!(r.tool_path, ["a", "b"]);
}
#[test]
fn failed_tool_started_write_stops_a_mutating_tool_only() {
    for (more, should_run) in [("mutating=true", false), ("idempotent=false", false), ("", true)] {
        let p = pack("allow_mutating=true", &tool("t", more));
        let mut s = RefusingStore { refuse: "tool_started", ..Default::default() };
        let x = Exec::default();
        let mut rec = SessionRecorder::new("sess", &mut s).unwrap();
        let r = run_router_with_resume(&p, "id", &mut ProvenanceLedger::new(), &Dec::new(&[("t", 0.9)]), &Front("{}"), &x, &|_| unreachable!(), &[], Some(&mut rec));
        assert_eq!(!x.ran.borrow().is_empty(), should_run, "{more}");
        assert_eq!(r.is_ok(), should_run, "{more}");
    }
}
/// Loads one nested router pack for any path.
struct Nested(RouterPack);
impl NodeLoader for Nested {
    fn load_node(&self, _: &str) -> Result<NodeRef, ProviderError> { Ok(NodeRef::Router(self.0.clone())) }
}
fn run_nested(p: &RouterPack, child: &RouterPack, l: &mut ProvenanceLedger, d: &Dec, x: &Exec, ev: &[SessionEvent], s: &mut MemorySessionStore)
    -> Result<RouterResult, ProviderError> {
    let mut rec = SessionRecorder::new("sess", s).unwrap();
    let mut ctx = RuntimeContext {
        decision: d,
        frontier: &Front("{}"),
        executor: x,
        hooks: &HookChain::new(p.hooks.clone()),
        hook_handler: &StaticHookHandler,
        node_loader: &Nested(child.clone()),
        recorder: Some(&mut rec),
        session_id: "sess".into(),
        depth: 0,
        active_packs: [p.name.clone()].into(),
    };
    run_router_ctx(p, "id", l, ev, &mut ctx)
}
fn wrapper_tool() -> String {
    "[[tools]]\nid='sub'\ndescription='sub'\nkind='self_recurse'\nnode_pack='child.toml'\n".into()
}
#[test]
fn interrupted_sub_router_is_rerun_only_if_its_tools_are_read_only_and_idempotent() {
    for (more, rerun) in [("mutating=true\nidempotent=false", false), ("mutating=true", false), ("", true)] {
        let p = pack("allow_mutating=true", &wrapper_tool());
        let mut child = pack("allow_mutating=true", &tool("t", more));
        child.name = "child".into();
        let d = Dec::new(&[("sub", 0.9), ("t", 0.8)]);
        let mut s = MemorySessionStore::default();
        let x1 = Exec { fail: true, ..Default::default() };
        assert!(run_nested(&p, &child, &mut ProvenanceLedger::new(), &d, &x1, &[], &mut s).is_err());
        assert_eq!(x1.ran.borrow().len(), 1);
        let ev = s.load_all().unwrap();
        let x2 = Exec::default();
        let r = run_nested(&p, &child, &mut ProvenanceLedger::new(), &d, &x2, &ev, &mut s).unwrap();
        assert_eq!(!x2.ran.borrow().is_empty(), rerun, "{more}");
        assert_eq!(r.escalated.is_empty(), rerun, "{more}: {:?}", r.escalated);
    }
}
