//! Runs the real binary against a small local stand-in for the Gemini API, to test `eval` and
//! `refine` end to end. The stand-in follows fixed rules. It says nothing about model quality.
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

/// The fast model answers "all" to the literal question, and reads the text correctly when
/// asked whether the promise is limited. `bad` proposals do not help.
fn answer(path: &str, body: &Value, proposals: &Value) -> Value {
    let input = body["input"].as_str().unwrap();
    if path.contains("decisions") {
        let limited = input.contains("only for clauses");
        let answers: serde_json::Map<String, Value> = body["questions"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(id, q)| {
                let asks_right = q["instructions"].as_str().unwrap().contains("promise");
                let a = if q["type"] == "noul" {
                    json!({"type": "noul", "noul": if asks_right && limited { 0.97 } else { 0.03 }, "confidence": 0.9})
                } else {
                    let label = if asks_right && limited { "some" } else { "all" };
                    json!({"type": "choice", "choice": label, "confidence": 0.9, "probabilities": {label: 0.95}})
                };
                (id.clone(), a)
            })
            .collect();
        return json!({"answers": answers, "usage": {"total_input_tokens": 10}});
    }
    let text = if input.contains("Expert label") { proposals.to_string() } else { json!({"scope": "all"}).to_string() };
    json!({"model": "m", "steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}]})
}

fn handle(mut stream: TcpStream, proposals: &Value) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 65536];
    let (head, body) = loop {
        let n = stream.read(&mut chunk).unwrap();
        if n == 0 {
            return;
        }
        buf.extend_from_slice(&chunk[..n]);
        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
        let head = String::from_utf8_lossy(&buf[..end]).to_string();
        let length: usize = head
            .lines()
            .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
            .unwrap();
        if buf.len() >= end + 4 + length {
            break (head, buf[end + 4..end + 4 + length].to_vec());
        }
    };
    let reply = answer(head.lines().next().unwrap(), &serde_json::from_slice(&body).unwrap(), proposals).to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    );
}

struct Lab {
    dir: PathBuf,
    url: String,
    calls: Arc<AtomicUsize>,
}

impl Lab {
    fn new(name: &str, proposals: Value) -> Self {
        let dir = std::env::temp_dir().join(format!("decflow_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                counter.fetch_add(1, Ordering::SeqCst);
                let proposals = proposals.clone();
                thread::spawn(move || handle(stream, &proposals));
            }
        });
        let lab = Lab { dir, url, calls };
        lab.write("pack.toml", PACK);
        let rows: Vec<String> = (0..120)
            .map(|i| {
                let (text, gold) = if i % 4 == 0 { ("limited, only for clauses (a) and (b)", "some") } else { ("given in general", "all") };
                json!({"id": format!("r{i}"), "group": format!("doc{i}"), "input": format!("Contract {i}. The promise is {text}."), "gold": {"scope": gold}}).to_string()
            })
            .collect();
        lab.write("data.jsonl", &rows.join("\n"));
        lab
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
    fn write(&self, name: &str, text: &str) {
        fs::write(self.path(name), text).unwrap();
    }
    fn run(&self, args: &[&str]) -> (bool, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_decflow"))
            .args(args)
            .current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("GEMINI_API_KEY", "test")
            .env("GEMINI_BASE_URL", &self.url)
            .env("DECFLOW_HTTP_MAX_RETRIES", "0")
            .output()
            .unwrap();
        let text = if out.status.success() { out.stdout } else { out.stderr };
        (out.status.success(), String::from_utf8(text).unwrap())
    }
    fn json(&self, args: &[&str]) -> Value {
        let (ok, text) = self.run(args);
        assert!(ok, "{text}");
        serde_json::from_str(&text).unwrap()
    }
}

const PACK: &str = r#"name = "p"
[[checks]]
kind = "permuted_choice"
key = "scope"
instructions = "Which covenants need consent?"
n_orders = 1
criteria = { all = "every covenant", some = "only named covenants" }
"#;

fn good_proposals() -> Value {
    json!({"diagnosis": "The labels are about the promise.", "candidates": [
        {"kind": "reworded", "instructions": "Which covenants?", "criteria": {"all": "x", "some": "y"}},
        {"kind": "composed", "instructions": "What does the promise cover?", "criteria": {"all": "x", "some": "y"},
         "facts": {"limited": "Is the promise limited?"},
         "rules": [{"when": {"limited": true}, "label": "some"}, {"when": {"limited": false}, "label": "all"}]}
    ]})
}

#[test]
fn eval_shows_errors_that_no_uncertainty_signal_caught() {
    let lab = Lab::new("eval", json!({}));
    let r = lab.json(&["eval", "--pack", "pack.toml", "--dataset", "data.jsonl", "--rows-out", "rows.jsonl", "--resamples", "10"]);
    assert_eq!(r["questions_by_errors"], json!([{"check": "scope", "errors": 30, "decisions": 120}]));
    let check = &r["per_check"]["scope"];
    assert_eq!(check["routes"]["automatic_errors"], 30);
    assert_eq!(check["most_common_error"], json!({"gold": "some", "answered": "all", "count": 30}));
    let rows = fs::read_to_string(lab.path("rows.jsonl")).unwrap();
    assert_eq!(rows.lines().count(), 120);
    let first: Value = serde_json::from_str(rows.lines().next().unwrap()).unwrap();
    assert_eq!((&first["row"], &first["final"], &first["gold"]), (&json!("r0"), &json!("all"), &json!("some")));

    // A second run is served from the cache and gives the same result with any number of jobs.
    let calls = lab.calls.load(Ordering::SeqCst);
    let again = lab.json(&["eval", "--pack", "pack.toml", "--dataset", "data.jsonl", "--jobs", "1", "--resamples", "10"]);
    assert_eq!(lab.calls.load(Ordering::SeqCst), calls);
    assert_eq!(again["per_check"], r["per_check"]);
}

#[test]
fn refine_finds_the_better_question_and_the_new_pack_meets_an_error_target() {
    let lab = Lab::new("refine", good_proposals());
    let report = lab.json(&["refine", "--pack", "pack.toml", "--dataset", "data.jsonl", "--out", "new.toml"]);
    assert_eq!(report["changed"], json!(["scope"]), "{report:#}");
    let check = &report["checks"][0];
    assert_eq!((&check["documents_shown"], &check["documents_kept_back"]), (&json!(60), &json!(60)));
    assert_eq!(check["tried"].as_array().unwrap().len(), 2);
    assert_eq!(check["on_kept_back_documents"]["errors_after"], 0);
    assert!(fs::read_to_string(lab.path("new.toml")).unwrap().contains("kind = \"composed\""));

    let tuned = lab.json(&["eval", "--pack", "new.toml", "--dataset", "data.jsonl", "--target-error", "0.05", "--pack-out", "tuned.toml", "--resamples", "10"]);
    assert_eq!(tuned["totals"]["errors"], 0);
    assert_eq!(tuned["per_check"]["scope"]["threshold"]["min_confidence"], 0.0);
    // The old question cannot be trusted at any confidence, so every answer is escalated.
    lab.json(&["eval", "--pack", "pack.toml", "--dataset", "data.jsonl", "--target-error", "0.05", "--pack-out", "old.toml", "--resamples", "10"]);
    let old = lab.json(&["eval", "--pack", "old.toml", "--dataset", "data.jsonl", "--resamples", "10"]);
    assert_eq!(old["totals"]["automatic"], 0);
}

#[test]
fn refine_keeps_the_old_question_when_no_proposal_helps() {
    let useless = json!({"candidates": [{"kind": "reworded", "instructions": "Which covenants?", "criteria": {"all": "x", "some": "y"}}]});
    let lab = Lab::new("useless", useless);
    let report = lab.json(&["refine", "--pack", "pack.toml", "--dataset", "data.jsonl", "--out", "new.toml"]);
    assert_eq!(report["changed"], json!([]));
    assert_eq!(report["checks"][0]["outcome"], "no proposal made fewer mistakes");
    assert!(fs::read_to_string(lab.path("new.toml")).unwrap().contains("Which covenants need consent?"));
}

#[test]
fn bad_input_is_explained() {
    let lab = Lab::new("bad", json!({}));
    lab.write("typo.jsonl", r#"{"id":"r","input":"x","gold":{"scope":"all"},"checks":["scop"]}"#);
    let (ok, text) = lab.run(&["eval", "--pack", "pack.toml", "--dataset", "typo.jsonl"]);
    assert!(!ok && text.contains("no check 'scop'"), "{text}");
    let (ok, text) = lab.run(&["eval", "--pack", "pack.toml", "--dataset", "data.jsonl", "--pack-out", "x.toml"]);
    assert!(!ok && text.contains("--target-error"), "{text}");
    assert!(!Path::new(&lab.path("x.toml")).exists());
}
