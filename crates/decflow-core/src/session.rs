use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One durable event appended to `~/.decflow/sessions/<session_id>/events.jsonl`
/// (same append-only JSONL durability principle as `vercel-labs/fx`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionEvent {
    pub seq: u64,
    pub session_id: String,
    pub kind: String,
    pub payload: Value,
}

/// Abstract session store so `decflow-core` stays WASM-ready (in-memory for tests/browsers,
/// append-only JSONL files on native CLI).
pub trait SessionStore {
    fn append(&mut self, event: &SessionEvent) -> Result<(), String>;
    fn load_all(&self) -> Result<Vec<SessionEvent>, String>;
}

#[derive(Debug, Default, Clone)]
pub struct MemorySessionStore {
    events: Vec<SessionEvent>,
}

impl MemorySessionStore {
    pub fn events(&self) -> &[SessionEvent] {
        &self.events
    }
}

impl SessionStore for MemorySessionStore {
    fn append(&mut self, event: &SessionEvent) -> Result<(), String> {
        self.events.push(event.clone());
        Ok(())
    }

    fn load_all(&self) -> Result<Vec<SessionEvent>, String> {
        Ok(self.events.clone())
    }
}

/// Helper wrapping a `SessionStore` with monotonic sequence numbers.
pub struct SessionRecorder<'a> {
    pub session_id: String,
    seq: u64,
    store: &'a mut dyn SessionStore,
}

impl<'a> SessionRecorder<'a> {
    pub fn new(session_id: impl Into<String>, store: &'a mut dyn SessionStore) -> Result<Self, String> {
        let existing = store.load_all()?;
        let next_seq = existing.last().map(|e| e.seq + 1).unwrap_or(0);
        Ok(Self {
            session_id: session_id.into(),
            seq: next_seq,
            store,
        })
    }

    pub fn emit(&mut self, kind: impl Into<String>, payload: Value) -> Result<(), String> {
        let ev = SessionEvent {
            seq: self.seq,
            session_id: self.session_id.clone(),
            kind: kind.into(),
            payload,
        };
        self.seq += 1;
        self.store.append(&ev)
    }

    pub fn next_seq(&self) -> u64 {
        self.seq
    }
}
