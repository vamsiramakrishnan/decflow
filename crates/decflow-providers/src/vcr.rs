use decflow_core::{
    sha256_hex, DecisionProvider, DecisionRequest, DecisionResponse, FrontierProvider,
    FrontierRequest, FrontierResponse, ProviderError,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VcrMode {
    #[default]
    Off,
    /// Serve strictly from disk cache (error on miss — reproducible offline evals).
    Read,
    /// Always call live provider and overwrite cache entry.
    Record,
    /// Serve from cache when present; otherwise call live and save to cache.
    Auto,
}

impl VcrMode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "read" => Self::Read,
            "record" => Self::Record,
            "auto" => Self::Auto,
            _ => Self::Off,
        }
    }
}

/// Content-addressed VCR disk cache wrapping any `DecisionProvider` + `FrontierProvider`.
/// Uses pure-Rust SHA-256 over canonical serialized requests so repeated `eval` / `calibrate`
/// runs stay cheap and bit-for-bit reproducible.
pub struct VcrProvider<P> {
    inner: P,
    dir: PathBuf,
    mode: VcrMode,
}

impl<P> VcrProvider<P> {
    pub fn new(inner: P, dir: PathBuf, mode: VcrMode) -> Self {
        Self { inner, dir, mode }
    }

    pub fn default_dir() -> PathBuf {
        let base = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        PathBuf::from(base).join(".decflow").join("vcr")
    }

    fn key_path(&self, kind: &str, canonical_json: &[u8]) -> PathBuf {
        let hash = sha256_hex(canonical_json);
        self.dir.join(kind).join(format!("{hash}.json"))
    }
}

/// Write through a temporary file, so an interrupted run never leaves half a cache entry.
fn write_whole(path: &Path, text: &str) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{n}.tmp", std::process::id()));
    if fs::write(&tmp, text).and_then(|_| fs::rename(&tmp, path)).is_err() {
        let _ = fs::remove_file(&tmp);
    }
}

impl<P: DecisionProvider> DecisionProvider for VcrProvider<P> {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        if self.mode == VcrMode::Off {
            return self.inner.decide(req);
        }
        let canon = serde_json::to_vec(req).map_err(|e| ProviderError::Protocol(e.to_string()))?;
        let path = self.key_path("decide", &canon);
        if matches!(self.mode, VcrMode::Read | VcrMode::Auto) && path.exists() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| ProviderError::Transport(format!("VCR read failed: {e}")))?;
            return serde_json::from_str(&raw)
                .map_err(|e| ProviderError::Protocol(format!("VCR decode failed: {e}")));
        }
        if self.mode == VcrMode::Read {
            return Err(ProviderError::Transport(format!(
                "VCR cache miss (mode=read): {}",
                path.display()
            )));
        }
        let resp = self.inner.decide(req)?;
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string(&resp) {
            write_whole(&path, &text);
        }
        Ok(resp)
    }
}

impl<P: FrontierProvider> FrontierProvider for VcrProvider<P> {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        if self.mode == VcrMode::Off {
            return self.inner.generate(req);
        }
        let canon = serde_json::to_vec(req).map_err(|e| ProviderError::Protocol(e.to_string()))?;
        let path = self.key_path("frontier", &canon);
        if matches!(self.mode, VcrMode::Read | VcrMode::Auto) && path.exists() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| ProviderError::Transport(format!("VCR read failed: {e}")))?;
            return serde_json::from_str(&raw)
                .map_err(|e| ProviderError::Protocol(format!("VCR decode failed: {e}")));
        }
        if self.mode == VcrMode::Read {
            return Err(ProviderError::Transport(format!(
                "VCR cache miss (mode=read): {}",
                path.display()
            )));
        }
        let resp = self.inner.generate(req)?;
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string(&resp) {
            write_whole(&path, &text);
        }
        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use decflow_core::{ApiUsage, DecisionAnswer, DecisionQuestion};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingDec(Arc<AtomicUsize>);
    impl DecisionProvider for CountingDec {
        fn decide(&self, _req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(DecisionResponse {
                answers: BTreeMap::from([("q".into(), DecisionAnswer::Noul { noul: 0.8, confidence: 0.9 })]),
                usage: ApiUsage::default(),
            })
        }
    }

    #[test]
    fn vcr_caches_and_serves_read_mode_offline() {
        let dir = std::env::temp_dir().join(format!("decflow_vcr_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let calls = Arc::new(AtomicUsize::new(0));
        let req = DecisionRequest {
            model: "gemini-decision-2".into(),
            input: "hello".into(),
            questions: BTreeMap::from([("q".into(), DecisionQuestion::Noul { instructions: "yes?".into() })]),
        };

        let auto = VcrProvider::new(CountingDec(Arc::clone(&calls)), dir.clone(), VcrMode::Auto);
        let _ = auto.decide(&req).unwrap();
        let _ = auto.decide(&req).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let ro = VcrProvider::new(CountingDec(Arc::clone(&calls)), dir.clone(), VcrMode::Read);
        let resp = ro.decide(&req).unwrap();
        assert!((resp.answers["q"].as_noul() - 0.8).abs() < 1e-6);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
