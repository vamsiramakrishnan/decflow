//! `decflow check` finds mistakes in a pack without calling a model.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn decflow(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_decflow")).args(args).env_remove("GEMINI_API_KEY").output().unwrap();
    (out.status.success(), String::from_utf8([out.stdout, out.stderr].concat()).unwrap())
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("decflow_{name}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn every_template_and_example_passes() {
    let dir = folder("check");
    for t in ["adk", "acp", "llm", "dag"] {
        decflow(&["init", t, "-o", dir.join(t).to_str().unwrap()]);
    }
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
    let packs = [dir, examples].map(|d| fs::read_dir(d).unwrap()).into_iter().flatten().map(|f| f.unwrap().path());
    for pack in packs.filter(|p| !p.ends_with("hooks_example.toml")) {
        let (ok, said) = decflow(&["check", "--pack", pack.to_str().unwrap()]);
        assert!(ok, "{said}");
    }
}

#[test]
fn a_tool_or_guard_that_cannot_run_is_found() {
    let dir = folder("check_tools");
    let router = dir.join("router.toml");
    fs::write(dir.join("called.toml"), "name='c'\nchecks=[]\ntypo=1").unwrap();
    fs::write(dir.join("empty.toml"), "name='e'\nchecks=[]").unwrap();
    let deep = "name='d'\ngoal='g'\nmax_recurse_depth=1\n[[tools]]\nid='t'\ndescription='d'\nkind='self_recurse'\nnode_pack='empty.toml'";
    fs::write(dir.join("deep.toml"), deep).unwrap();
    let guard = |rest: &str| format!("kind='stop'\n[[hooks]]\nid='h'\non=['pre_tool_call']\nbackend={{type='decision_pack', {rest}}}");
    for (tool, says) in [
        ("kind='self_recurse'\nnode_pack='called.toml'".into(), "called.toml: TOML parse error"),
        ("kind='self_recurse'\nnode_pack='router.toml'".into(), "pack 'r' ends up calling itself"),
        ("kind='self_recurse'\nnode_pack='deep.toml'".into(), "deep.toml: tool 't' goes deeper than max_recurse_depth"),
        ("kind='self_recurse'".into(), "tool 't' needs `node_pack`"),
        ("kind='tool'\ncommand='ls'".into(), "tool 't' needs `cmd`"),
        (guard("pack='called.toml'"), "called.toml: TOML parse error"),
        (guard("pack='router.toml'"), "not a cascade pack"),
        (guard("pack='empty.toml', deny_if_any=['bad=yes']"), "pack 'e' has no check 'bad'"),
    ] {
        fs::write(&router, format!("name='r'\ngoal='g'\n[[tools]]\nid='t'\ndescription='d'\n{tool}")).unwrap();
        let (ok, said) = decflow(&["check", "--pack", router.to_str().unwrap()]);
        assert!(!ok && said.contains(says), "{said}");
    }
}
