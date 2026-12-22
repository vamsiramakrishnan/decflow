//! `decflow serve` answers a bad request with an error and keeps running.
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn a_bad_request_gets_an_error_and_the_server_keeps_running() {
    let home = std::env::temp_dir().join(format!("decflow_serve_{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_decflow"))
        .arg("serve")
        .env("HOME", &home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "decide", "params": {"input": "x", "question": "y"}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "replay", "params": {"session_id": "none", "hooks": "/no/such/file.toml"}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "schema"}),
    ];
    let mut stdin = child.stdin.take().unwrap();
    for r in &requests {
        writeln!(stdin, "{r}").unwrap();
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 3, "{replies:?}");
    assert!(replies[0]["error"]["message"].as_str().unwrap().contains("options"));
    assert_eq!(replies[1]["id"], 2);
    assert!(replies[1].get("error").is_some());
    assert!(replies[2].get("result").is_some());
}
