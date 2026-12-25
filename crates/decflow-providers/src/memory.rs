//! Remember every answer, so that nothing is paid for twice: a stopped run continues, the same
//! text is asked about once, and a pile that grew costs only what is new.
use decflow_core::{
    sha256_hex, ApiUsage, DecisionProvider, DecisionRequest, DecisionResponse, FrontierProvider, FrontierRequest, FrontierResponse, ProviderError,
};
use serde::{de::DeserializeOwned, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, PoisonError};

const KEY: usize = 32;

/// One of 256 files of answers. A line is the hash of a request, a space and the reply.
/// In memory there is only where each line is, so that millions of them fit.
struct Shelf {
    file: File,
    at: HashMap<u128, (u64, usize)>,
}

impl Shelf {
    fn open(path: &Path) -> io::Result<Self> {
        path.parent().map_or(Ok(()), fs::create_dir_all)?;
        let mut file = OpenOptions::new().read(true).append(true).create(true).open(path)?;
        let (mut at, mut pos, mut line, mut whole) = (HashMap::new(), 0, Vec::new(), true);
        let mut lines = BufReader::new(&file);
        while lines.read_until(b'\n', &mut line)? > 0 {
            whole = line.ends_with(b"\n");
            let key = line.get(..KEY).and_then(|k| std::str::from_utf8(k).ok()).and_then(|k| u128::from_str_radix(k, 16).ok());
            if let Some(key) = key.filter(|_| whole) {
                at.insert(key, (pos + KEY as u64 + 1, line.len() - KEY - 2));
            }
            pos += line.len() as u64;
            line.clear();
        }
        if !whole {
            file.write_all(b"\n")?; // A run was cut off in the middle of this line.
        }
        Ok(Self { file, at })
    }

    fn get(&mut self, key: u128) -> Option<Vec<u8>> {
        let (start, len) = *self.at.get(&key)?;
        let mut reply = vec![0; len];
        self.file.seek(SeekFrom::Start(start)).ok()?;
        self.file.read_exact(&mut reply).ok()?;
        Some(reply)
    }

    fn put(&mut self, key: u128, reply: &str) -> io::Result<()> {
        let line = format!("{key:032x} {reply}\n");
        self.file.write_all(line.as_bytes())?; // In one write, as other runs may add lines too.
        let start = self.file.stream_position()? - line.len() as u64;
        self.at.insert(key, (start + KEY as u64 + 1, reply.len()));
        Ok(())
    }
}

/// Keeps replies under the hash of the whole request: model, text and questions. The text itself is not kept.
pub struct Memory<P> {
    inner: P,
    dir: PathBuf,
    /// Look answers up. Without it all are asked again, and kept.
    recall: bool,
    /// `None` for a shelf that cannot be opened: its answers are not kept.
    shelves: Mutex<HashMap<String, Option<Shelf>>>,
    asking: Mutex<HashSet<u128>>,
    asked: Condvar,
}

impl<P> Memory<P> {
    pub fn new(inner: P, dir: PathBuf, recall: bool) -> Self {
        Self { inner, dir, recall, shelves: Mutex::default(), asking: Mutex::default(), asked: Condvar::new() }
    }

    fn on_shelf<T>(&self, hash: &str, f: impl FnOnce(&mut Shelf) -> T) -> Option<T> {
        let mut shelves = self.shelves.lock().unwrap_or_else(PoisonError::into_inner);
        let open = || Shelf::open(&self.dir.join(&hash[..2])).ok();
        shelves.entry(hash[..2].to_string()).or_insert_with(open).as_mut().map(f)
    }

    fn reply<T: Serialize + DeserializeOwned>(
        &self,
        request: &impl Serialize,
        usage: impl Fn(&mut T) -> &mut ApiUsage,
        ask: impl FnOnce() -> Result<T, ProviderError>,
    ) -> Result<T, ProviderError> {
        let request = serde_json::to_vec(request).map_err(|e| ProviderError::Protocol(e.to_string()))?;
        let hash = sha256_hex(&request);
        let key = u128::from_str_radix(&hash[..KEY], 16).unwrap_or_default();
        let lock = || self.asking.lock().unwrap_or_else(PoisonError::into_inner);
        let mut asking = lock();
        while asking.contains(&key) {
            // The same text is being asked about right now.
            asking = self.asked.wait(asking).unwrap_or_else(PoisonError::into_inner);
        }
        asking.insert(key);
        drop(asking);
        let known = if self.recall { self.on_shelf(&hash, |s| s.get(key)).flatten() } else { None };
        let reply = match known.and_then(|k| serde_json::from_slice(&k).ok()) {
            Some(known) => Ok(known),
            None => ask().map(|mut reply| {
                // It costs nothing the next time.
                let paid = std::mem::take(usage(&mut reply));
                if let Ok(text) = serde_json::to_string(&reply) {
                    self.on_shelf(&hash, |s| s.put(key, &text));
                }
                *usage(&mut reply) = paid;
                reply
            }),
        };
        lock().remove(&key);
        self.asked.notify_all();
        reply
    }
}

impl<P: DecisionProvider> DecisionProvider for Memory<P> {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        self.reply(req, |r: &mut DecisionResponse| &mut r.usage, || self.inner.decide(req))
    }
}

impl<P: FrontierProvider> FrontierProvider for Memory<P> {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        self.reply(req, |r: &mut FrontierResponse| &mut r.usage, || self.inner.generate(req))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::DecisionAnswer;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    struct Slow(AtomicUsize);
    impl DecisionProvider for Slow {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(20));
            let answers = BTreeMap::from([("q".to_string(), DecisionAnswer::Score { score: req.input.text().len() as f64, confidence: 1.0 })]);
            Ok(DecisionResponse { answers, usage: ApiUsage { total_input_tokens: 9, ..Default::default() } })
        }
    }

    #[test]
    fn nothing_is_asked_twice_and_a_cut_off_line_does_no_harm() {
        let dir = std::env::temp_dir().join(format!("decflow_memory_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let run = |texts: &[&str], recall| {
            let memory = Memory::new(Slow(AtomicUsize::new(0)), dir.clone(), recall);
            let ask = |t: &str| memory.decide(&DecisionRequest { model: "m".into(), input: t.into(), questions: BTreeMap::new() }).unwrap();
            let paid: u64 = thread::scope(|s| {
                let all: Vec<_> = texts.iter().map(|t| s.spawn(|| {
                    let r = ask(t);
                    assert!(matches!(r.answers["q"], DecisionAnswer::Score { score, .. } if score == t.len() as f64));
                    r.usage.total_input_tokens as u64
                })).collect();
                all.into_iter().map(|t| t.join().unwrap()).sum()
            });
            (memory.inner.0.load(Ordering::SeqCst), paid)
        };
        assert_eq!(run(&["same", "same", "same", "other one"], true), (2, 18));
        assert_eq!(run(&["same", "other one", "third"], true), (1, 9));
        for shelf in fs::read_dir(&dir).unwrap().flatten() {
            let text = fs::read(shelf.path()).unwrap();
            fs::write(shelf.path(), &text[..text.len() - 3]).unwrap();
        }
        assert_eq!(run(&["same", "other one", "third"], true).0, 3);
        assert_eq!(run(&["same", "other one", "third"], true).0, 0);
        assert_eq!(run(&["same"], false).0, 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
