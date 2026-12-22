use decflow_core::{SessionEvent, SessionStore};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Durable append-only JSONL session store under `~/.decflow/sessions/<id>/events.jsonl`
/// (override root via `DECFLOW_SESSIONS_DIR`).
#[derive(Debug, Clone)]
pub struct JsonlSessionStore {
    pub session_id: String,
    pub path: PathBuf,
}

impl JsonlSessionStore {
    pub fn default_root() -> PathBuf {
        if let Ok(custom) = env::var("DECFLOW_SESSIONS_DIR") {
            return PathBuf::from(custom);
        }
        let home = env::var("HOME").unwrap_or_else(|_| ".".into());
        PathBuf::from(home).join(".decflow").join("sessions")
    }

    pub fn new_session_id() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        format!("drun_{:x}_{:x}", nanos & 0xFFFF_FFFF_FFFF, pid)
    }

    pub fn open(session_id: impl Into<String>) -> Result<Self, String> {
        let id = session_id.into();
        let dir = Self::default_root().join(&id);
        fs::create_dir_all(&dir).map_err(|e| format!("create session dir failed: {e}"))?;
        Ok(Self {
            session_id: id,
            path: dir.join("events.jsonl"),
        })
    }

    pub fn list_sessions() -> Vec<(String, PathBuf, usize)> {
        let root = Self::default_root();
        let Ok(rd) = fs::read_dir(&root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let events = p.join("events.jsonl");
                if events.exists() {
                    let id = entry.file_name().to_string_lossy().to_string();
                    let count = fs::File::open(&events)
                        .map(|f| BufReader::new(f).lines().count())
                        .unwrap_or(0);
                    out.push((id, events, count));
                }
            }
        }
        out.sort_by(|a, b| b.0.cmp(&a.0));
        out
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl SessionStore for JsonlSessionStore {
    fn append(&mut self, event: &SessionEvent) -> Result<(), String> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| format!("open session log failed: {e}"))?;
        let line = serde_json::to_string(event).map_err(|e| format!("encode event failed: {e}"))?;
        writeln!(file, "{line}").map_err(|e| format!("write session event failed: {e}"))?;
        file.flush().map_err(|e| format!("flush session event failed: {e}"))?;
        Ok(())
    }

    fn load_all(&self) -> Result<Vec<SessionEvent>, String> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let file = fs::File::open(&self.path).map_err(|e| format!("read session log failed: {e}"))?;
        let mut events = Vec::new();
        for line in BufReader::new(file).lines() {
            let l = line.map_err(|e| format!("read line failed: {e}"))?;
            let trimmed = l.trim();
            if trimmed.is_empty() {
                continue;
            }
            let ev: SessionEvent =
                serde_json::from_str(trimmed).map_err(|e| format!("parse session event failed: {e}"))?;
            events.push(ev);
        }
        Ok(events)
    }
}
