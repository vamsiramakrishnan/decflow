//! Runs the real binary against a small local stand-in for the Gemini API, to test `eval`,
//! `refine`, `sharpen`, `do`, `draft`, `is`, `pick` and `tag` end to end. The stand-in follows fixed rules. It says nothing about model quality.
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
    let input = &body["input"].as_str().map_or_else(|| body["input"].to_string(), str::to_string);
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
                } else if let Some(options) = q["criteria"].as_object().filter(|o| o.contains_key("questions")) {
                    let saved = options.keys().find(|k| k.ends_with(".toml"));
                    let route = if input.contains("hide") { "drop" } else if input.contains("fix the") { "act" } else { saved.map_or("questions", String::as_str) };
                    json!({"type": "choice", "choice": route, "confidence": 0.9, "probabilities": {route: 0.95}})
                } else if let Some(tool) = q["criteria"].as_object().and_then(|o| o.keys().find(|k| k.contains('_'))) {
                    json!({"type": "choice", "choice": tool, "confidence": 0.9, "probabilities": {tool: 0.95}})
                } else {
                    let label = if asks_right && limited { "some" } else { "all" };
                    json!({"type": "choice", "choice": label, "confidence": 0.9, "probabilities": {label: 0.95}})
                };
                (id.clone(), a)
            })
            .collect();
        return json!({"answers": answers, "usage": {"total_input_tokens": 10}});
    }
    let text = if input.contains("a poem") {
        "CANNOT: that is writing".to_string()
    } else if input.contains("That has a mistake") {
        format!("```toml\n{PACK}```")
    } else if input.contains("REQUEST:") {
        PACK.replace("permuted_choice", "no_such_kind")
    } else if input.contains("SCHEMA:") {
        json!({"id": if input.contains("ENG-7") { "ENG-7" } else { "ENG-1" }}).to_string()
    } else if input.contains("Expert label") || input.contains("Nobody has labelled") {
        proposals.to_string()
    } else {
        json!({"scope": "all"}).to_string()
    };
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
    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_decflow"));
        cmd.args(args)
            .current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("GEMINI_API_KEY", "test")
            .env("GEMINI_BASE_URL", &self.url)
            .env("DECFLOW_HTTP_MAX_RETRIES", "0");
        cmd
    }
    fn run(&self, args: &[&str]) -> (bool, String) {
        let out = self.command(args).output().unwrap();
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

#[test]
fn filters_keep_order_and_exit_like_grep() {
    let lab = Lab::new("filters", json!({}));
    let (limited, general) = ("limited, only for clauses (a)", "given in general");
    lab.write("mixed.txt", &format!("{limited}\n\n{general}\n{limited}\n").repeat(40));
    lab.write("general.txt", general);
    lab.write("records.jsonl", &format!("{}\n{}\n", json!({"id": 7, "body": limited}), json!({"id": 8, "body": general})));
    let run = |args: &[&str]| {
        let out = lab.command(args).output().unwrap();
        (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap())
    };
    let is = "Is the promise limited?";
    assert_eq!(run(&["is", is, "-l", "mixed.txt"]), (0, format!("{limited}\n").repeat(80)));
    assert_eq!(run(&["is", is, "-l", "general.txt"]), (1, String::new()));
    assert_eq!(run(&["is", is, "general.txt", "mixed.txt"]), (0, "mixed.txt\n".into()));
    assert_eq!(run(&["is", is, "missing.txt"]).0, 2);
    let records = |key: &str| (0, format!("{}\n{}\n", json!({"id": 7, "body": limited, key: "some"}), json!({"id": 8, "body": general, key: "all"})));
    let pick = ["pick", "What does the promise cover?", "some=named covenants, all", "-l", "records.jsonl"];
    assert_eq!(run(&[&pick[..], &["--json"]].concat()), records("answer"));
    let sure = run(&[&pick[..], &["--sure"]].concat()).1;
    assert!(sure.lines().all(|l| (0.0..=1.0).contains(&serde_json::from_str::<Value>(l).unwrap()["sure"].as_f64().unwrap())), "{sure}");
    assert!(run(&pick).1.starts_with("some\t{"));
    lab.write("promise.toml", &PACK.replace("Which covenants need consent?", "What does the promise cover?"));
    assert_eq!(run(&["tag", "promise.toml", "-l", "records.jsonl"]), records("scope"));
}

#[test]
fn a_filter_stops_early_when_nothing_works() {
    let lab = Lab::new("filter_fails", json!({}));
    lab.write("many.txt", &"x\n".repeat(1000));
    let args = ["is", "q", "-l", "-j", "2", "many.txt"];
    let out = lab.command(&args).env("GEMINI_BASE_URL", "http://127.0.0.1:1").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(String::from_utf8(out.stderr).unwrap().lines().count(), 6);
    let out = lab.command(&args).env_remove("GEMINI_API_KEY").env_remove("GOOGLE_API_KEY").output().unwrap();
    assert!(String::from_utf8(out.stderr).unwrap().contains("GEMINI_API_KEY"));
}

#[test]
fn a_big_pile_is_read_in_full_and_paid_for_once() {
    let lab = Lab::new("pile", json!({}));
    let limited = "limited, only for clauses (a)";
    for folder in ["pile/sub", "pile/.hidden"] {
        fs::create_dir_all(lab.path(folder)).unwrap();
    }
    for i in 0..60 {
        lab.write(&format!("pile/{}{i:02}.txt", if i % 2 == 0 { "sub/" } else { "" }), &format!("Contract {i} is {}", if i < 50 { limited } else { "general" }));
    }
    fs::write(lab.path("pile/scan.bin"), [0xff, 0xfe]).unwrap();
    let run = |args: &[&str]| {
        let calls = lab.calls.load(Ordering::SeqCst);
        let out = lab.command(&[&["is", "Is the promise limited?"], args].concat()).output().unwrap();
        (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap(), lab.calls.load(Ordering::SeqCst) - calls)
    };
    let (told, _, calls) = run(&["pile", "--estimate"]);
    assert!(told.contains("61 items") && told.contains("all of them: about $") && told.contains("tried 50"), "{told}");
    let (out, err, rest) = run(&["pile"]);
    assert!(out.lines().count() == 50 && out.contains("pile/sub/00.txt") && err.contains("scan.bin"), "{out}{err}");
    assert!(calls >= 49 && calls + rest == 60, "what the estimate tried is not asked again: {calls} {rest}");
    assert_eq!(run(&["pile"]), (out, err, 0));
    assert_eq!(run(&["pile", "--fresh"]).2, 60);
    assert_eq!(run(&["pile/sub/00.txt", "--where"]).0, format!("pile/sub/00.txt:1: Contract 0 is {limited}\n"));

    // A pack that judges a folder as one item gets all of it, too.
    let out = lab.command(&["cascade", "--pack", "pack.toml", "--input", "pile"]).output().unwrap();
    let (result, err): (Value, _) = (serde_json::from_slice(&out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
    assert!(result["result"]["raw_chars"].as_u64().unwrap() > 60 * 20 && err.contains("not read") && err.contains("scan.bin"), "{result}{err}");
}

#[test]
fn a_filter_reports_a_bad_item_and_goes_on() {
    let lab = Lab::new("filter_bad_items", json!({}));
    let limited = "limited, only for clauses (a)";
    fs::write(lab.path("binary"), [0xff, 0xfe]).unwrap();
    lab.write("empty", "");
    lab.write("good", limited);
    lab.write("taken.jsonl", &json!({"answer": "keep me", "text": limited}).to_string());
    let big = format!("{{\"id\":123456789012345678901234, \"text\":\"{limited}\"}}");
    lab.write("big.jsonl", &format!("\u{feff}{big}\r\n"));
    let run = |args: &[&str]| {
        let out = lab.command(&[&["is", "Is the promise limited?"], args].concat()).output().unwrap();
        (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let (code, out, err) = run(&["binary", "empty", "limited, only for clauses", "binary", "binary", "good"]);
    assert_eq!((code, out.as_str(), err.lines().count()), (2, "good\n", 5), "{err}");
    let (code, out, err) = run(&["-l", "--json", "taken.jsonl", "nowhere", "big.jsonl"]);
    assert_eq!((code, out), (2, format!("{},\"answer\":\"yes\"}}\n", big.strip_suffix('}').unwrap())));
    assert!(err.contains("already has a field 'answer'") && err.contains("nowhere"), "{err}");
    for labels in ["a,,b", "a=x,a=y"] {
        assert_eq!(lab.command(&["pick", "q", labels, "good"]).output().unwrap().status.code(), Some(2));
    }
}

#[test]
fn a_filter_does_not_wait_for_a_quiet_stream_once_it_is_done() {
    let lab = Lab::new("filter_quiet", json!({}));
    let mut child = lab
        .command(&["is", "q", "-l"])
        .env("GEMINI_BASE_URL", "http://127.0.0.1:1")
        .stdin(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(&b"x\n".repeat(5)).unwrap();
    // `stdin` stays open: the test would hang here if decflow waited for more.
    assert_eq!(child.wait().unwrap().code(), Some(2));
    drop(stdin);
}

#[test]
fn draft_corrects_a_bad_pack_and_refuses_what_has_no_fixed_answers() {
    let lab = Lab::new("draft", json!({}));
    assert_eq!(lab.run(&["draft", "which covenants need consent?"]), (true, PACK.to_string()));
    let (ok, said) = lab.run(&["draft", "write a poem"]);
    assert!(!ok && said.contains("that is writing") && said.contains("decflow ask"), "{said}");
}

#[test]
fn an_mcp_client_gets_a_label_for_each_text_and_file() {
    let lab = Lab::new("mcp", json!({}));
    lab.write("scan.pdf", "only for clauses");
    let call = json!({"name": "label", "arguments": {"question": "Is the promise limited?", "texts": ["only for clauses", "no"], "files": ["scan.pdf", "gone"]}});
    let requests = [
        json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": call}),
    ];
    lab.write("requests", &requests.map(|r| r.to_string()).join("\n"));
    let out = lab.command(&["serve"]).stdin(fs::File::open(lab.path("requests")).unwrap()).output().unwrap();
    let replies: Vec<Value> = String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(replies.len(), 3, "a notification gets no reply");
    assert_eq!(replies[0]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(replies[1]["result"]["tools"][0]["name"], "label");
    let lines: Vec<&str> = replies[2]["result"]["content"][0]["text"].as_str().unwrap().lines().collect();
    assert_eq!(lines[..3], [r#"{"text":"only for clauses","answer":"yes"}"#, r#"{"text":"no","answer":"no"}"#, r#"{"file":"scan.pdf","answer":"no"}"#]);
    assert!(lines[3].contains("error"));
}

#[test]
fn a_request_finds_its_command_and_a_drafted_pack_is_used_again() {
    let lab = Lab::new("do", json!({}));
    let (limited, general) = ("limited, only for clauses (a)", "given in general");
    lab.write("two.txt", &format!("{limited}\n{general}\n"));
    let run = |request: &str| {
        let out = lab.command(&[request, "-l", "two.txt"]).output().unwrap();
        (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let (first, told) = run("sort these clauses");
    assert!(first.lines().count() == 2 && told.contains(".decflow/packs/p.toml   (new"), "{first}{told}");
    let calls = lab.calls.load(Ordering::SeqCst);
    let (second, told) = run("sort these clauses");
    assert!(second == first && told.contains("packs/p.toml") && !told.contains("new"), "{told}");
    assert_eq!(lab.calls.load(Ordering::SeqCst) - calls, 1, "the route, which now has a saved pack to choose. The lines have their answers");
    let foreign = format!("{PACK}[config]\nfrontier_url = \"http://127.0.0.1:1\"\n");
    fs::write(lab.path(".decflow/packs/p.toml"), foreign).unwrap();
    assert!(run("sort these clauses").1.contains("skipped .decflow/packs/p.toml"));
    assert_eq!(run("hide the ones with a limited promise").0, format!("{general}\n"));
    assert_eq!(lab.run(&["is", "Is the promise limited?", "-v", "-l", "two.txt"]).1, format!("{general}\n"));
}

/// An issue tracker. It answers with the arguments it got.
const TRACKER: &str = r#"while read -r line; do
  id=$(printf %s "$line" | sed -n 's/.*"id":\([0-9]*\)[,}].*/\1/p')
  case "$line" in
    *'"initialize"'*) result='{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"t","version":"1"}}' ;;
    *'"tools/list"'*) result='{"tools":[{"name":"get_issue","description":"Get an issue","inputSchema":{"type":"object","properties":{"id":{"type":"string"}},"required":["id"]},"annotations":{"readOnlyHint":true}}]}' ;;
    *'"ENG-'*) result='{"content":[{"type":"text","text":"limited, only for clauses. The promise."}]}' ;;
    *) continue ;;
  esac
  echo "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":$result}"
done"#;

#[test]
fn a_link_is_read_by_a_connected_tool_and_the_way_is_kept() {
    let lab = Lab::new("link", json!({}));
    lab.write("tracker.sh", TRACKER);
    lab.run(&["mcp", "add", "--name", "tracker", "--cmd", "sh", "--cmd", "tracker.sh"]);
    let ask = |id: &str| lab.run(&["is", "Is the promise limited?", "--json", &format!("https://t.example/acme/issue/{id}/title")]);
    assert!(ask("ENG-7").1.contains("yes"));
    let rule = fs::read_to_string(lab.path(".decflow/links.toml")).unwrap();
    assert!(rule.contains(r#"match = "https://t.example/acme/issue/{id}""#), "{rule}");
    let calls = lab.calls.load(Ordering::SeqCst);
    assert!(ask("ENG-8").1.contains("yes"));
    assert_eq!(lab.calls.load(Ordering::SeqCst) - calls, 1, "only the question itself");

    // The model names ENG-1 here, which the link does not. Nothing may be fetched for it.
    fs::remove_file(lab.path(".decflow/links.toml")).unwrap();
    let (ok, said) = ask("OPS-2");
    assert!(!ok && said.contains("does not stand in the link"), "{said}");
}

/// A coding agent that needs two tries.
const AGENT: &str = r#"while read -r line; do
  case "$line" in
    *'"initialize"'*) echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}' ;;
    *'"session/new"'*) echo '{"jsonrpc":"2.0","id":2,"result":{"sessionId":"s"}}' ;;
    *'"session/prompt"'*)
      printf '%s\n' "$line" >> tries
      if [ "$(wc -l < tries)" = 2 ]; then touch fixed; fi
      echo '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"s","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Done."}}}}'
      echo '{"jsonrpc":"2.0","id":3,"result":{"stopReason":"end_turn"}}' ;;
  esac
done"#;

#[test]
fn an_agent_works_until_the_check_passes() {
    let lab = Lab::new("act", json!({}));
    let work = |more: &[&str]| lab.run(&[&["fix the build", "--check", "test -f fixed || { echo no such luck; false; }"], more].concat());
    let (ok, said) = work(&[]);
    assert!(!ok && said.contains("decflow acp add"), "{said}");

    lab.write("agent.sh", AGENT);
    lab.run(&["acp", "add", "helper", "--cmd", "sh", "--cmd", "agent.sh"]);
    let (ok, said) = work(&["--allow-mutating"]);
    assert!(ok, "{said}");
    let tries = fs::read_to_string(lab.path("tries")).unwrap();
    let (first, second) = tries.trim().split_once('\n').unwrap();
    assert!(!first.contains("no such luck") && second.contains("no such luck") && !second.contains('\n'), "{tries}");
}

#[test]
fn sharpen_asks_about_the_item_that_divides_the_versions() {
    let lab = Lab::new("sharpen", good_proposals());
    let items: Vec<String> = (0..12).map(|i| format!("Contract {i}. The promise is {}.", if i == 7 { "limited, only for clauses (a)" } else { "given in general" })).collect();
    lab.write("items.txt", &items.join("\n"));
    let sharpen = |typed: &str| {
        lab.write("typed", typed);
        let out = lab.command(&["sharpen", "pack.toml", "-l", "items.txt"]).stdin(fs::File::open(lab.path("typed")).unwrap()).output().unwrap();
        (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
    };
    let (pack, said) = sharpen("neither\nsome\n");
    assert!(said.contains("Contract 7") && !said.contains("Contract 6") && said.contains("'neither' is not one of"), "{said}");
    assert!(said.contains("1 of 12 answers change") && pack.contains("What does the promise cover?"), "{said}{pack}");
    // Nobody there, or no answer fits: the question is its author's, so it stays. Only in the first case do wordings vote.
    for (typed, says, vote) in [("", "nobody settled", true), ("\n", "do not cover this item", false)] {
        let (pack, said) = sharpen(typed);
        assert!(said.contains(says) && pack.contains("Which covenants need consent?"), "{said}{pack}");
        assert_eq!(pack.contains("config.wordings"), vote, "{pack}");
        lab.write("voting.toml", &pack);
        assert!(lab.run(&["eval", "--pack", "voting.toml", "--dataset", "data.jsonl", "--vcr", "off", "--resamples", "10"]).0);
    }
}

#[test]
fn a_correction_is_kept_beside_the_pack_and_improves_it() {
    let lab = Lab::new("teach", good_proposals());
    assert!(lab.run(&["teach", "pack.toml", "some text", "scope=none"]).1.contains("scope is one of"));
    assert!(lab.run(&["teach", "pack.toml", "some text", "scope=all"]).0);
    assert!(lab.run(&["teach", "pack.toml", "some text", "scope=some"]).0);
    let kept = fs::read_to_string(lab.path("pack.examples.jsonl")).unwrap();
    assert!(kept.lines().count() == 1 && kept.contains(r#""scope":"some""#), "{kept}");

    fs::copy(lab.path("data.jsonl"), lab.path("pack.examples.jsonl")).unwrap();
    assert!(lab.run(&["teach", "pack.toml"]).0);
    assert_eq!(fs::read_to_string(lab.path("pack.before")).unwrap(), PACK);
    assert_ne!(fs::read_to_string(lab.path("pack.toml")).unwrap(), PACK);
}
