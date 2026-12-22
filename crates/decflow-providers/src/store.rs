use decflow_core::{SessionEvent, SessionStore};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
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
            .read(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| format!("open session log failed: {e}"))?;
        finish_last_line(&mut file).map_err(|e| format!("repair session log failed: {e}"))?;
        let mut line = serde_json::to_string(event).map_err(|e| format!("encode event failed: {e}"))?;
        line.push('\n');
        file.write_all(line.as_bytes())
            .map_err(|e| format!("write session event failed: {e}"))?;
        file.flush().map_err(|e| format!("flush session event failed: {e}"))?;
        Ok(())
    }

    fn load_all(&self) -> Result<Vec<SessionEvent>, String> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let raw = fs::read(&self.path).map_err(|e| format!("read session log failed: {e}"))?;
        let raw = String::from_utf8_lossy(&raw);
        let mut events = Vec::new();
        let mut lines = raw.split_inclusive('\n').peekable();
        while let Some(line) = lines.next() {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<SessionEvent>(line.trim()) {
                Ok(ev) => events.push(ev),
                // A crash during the last write leaves a line with no newline. It was never
                // a complete event. Damage anywhere else is still an error.
                Err(_) if lines.peek().is_none() && !line.ends_with('\n') => break,
                Err(e) => return Err(format!("parse session event failed: {e}")),
            }
        }
        Ok(events)
    }
}

/// Prepare a log whose last write was cut short, so the next event starts on its own line.
/// A complete event only gets its missing newline. A partial one is removed.
fn finish_last_line(file: &mut fs::File) -> std::io::Result<()> {
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    let mut last = [0u8; 1];
    file.seek(SeekFrom::Start(len - 1))?;
    file.read_exact(&mut last)?;
    if last == *b"\n" {
        return Ok(());
    }
    let mut raw = Vec::new();
    file.seek(SeekFrom::Start(0))?;
    file.read_to_end(&mut raw)?;
    let start = raw.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    if serde_json::from_slice::<SessionEvent>(&raw[start..]).is_ok() {
        file.write_all(b"\n")
    } else {
        file.set_len(start as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn event(seq: u64) -> SessionEvent {
        SessionEvent { seq, session_id: "s".into(), kind: "k".into(), payload: json!({"text": "é"}) }
    }

    fn store_with(name: &str, raw: &[u8]) -> JsonlSessionStore {
        let dir = env::temp_dir().join(format!("decflow_store_{name}_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events.jsonl");
        fs::write(&path, raw).unwrap();
        JsonlSessionStore { session_id: "s".into(), path }
    }

    fn seqs(store: &JsonlSessionStore) -> Vec<u64> {
        store.load_all().unwrap().iter().map(|e| e.seq).collect()
    }

    #[test]
    fn a_cut_off_last_event_is_ignored_and_replaced_by_the_next_one() {
        let full = serde_json::to_string(&event(0)).unwrap() + "\n";
        let second = serde_json::to_string(&event(1)).unwrap();
        // Every possible cut, including one inside a two-byte character.
        for cut in 1..second.len() {
            let mut raw = full.clone().into_bytes();
            raw.extend_from_slice(&second.as_bytes()[..cut]);
            let mut store = store_with("cut", &raw);
            assert_eq!(seqs(&store), [0], "cut at {cut}");
            store.append(&event(2)).unwrap();
            assert_eq!(seqs(&store), [0, 2], "cut at {cut}");
        }
    }

    #[test]
    fn a_complete_last_event_without_a_newline_is_kept() {
        let raw = serde_json::to_string(&event(0)).unwrap();
        let mut store = store_with("newline", raw.as_bytes());
        store.append(&event(1)).unwrap();
        assert_eq!(seqs(&store), [0, 1]);
    }

    #[test]
    fn damage_before_the_last_line_is_still_an_error() {
        let raw = format!("{{broken\n{}\n", serde_json::to_string(&event(0)).unwrap());
        assert!(store_with("damage", raw.as_bytes()).load_all().is_err());
    }
}
