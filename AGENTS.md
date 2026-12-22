# AGENTS.md — Working with `decflow`

## Verification
- Run unit tests: `cargo test --workspace`
- Build stripped native release binary: `cargo build --release --bin decflow`
- Always test `./target/release/decflow` (not an older binary on `$PATH`).
- Measure cold-start & size: `bash scripts/bench_cold_start.sh`

## Invariants (Do Not Break)
1. **Zero network/OS deps in `decflow-core`**: Keep `decflow-core` pure so it stays embeddable (WASM, Node via `napi-rs`, Python via `PyO3`).
2. **Compile-time Lane-3 quarantine**: `DelegateEnvelope` must NEVER gain `scratchpad`, `scores`, `probabilities`, or `trace` fields.
3. **Safety by construction**: Subprocess execution must stay `shell=false` (`Command::new(&cmd[0]).args(&cmd[1..])`); `mutating=true` tools stay hidden unless `allow_mutating=true`.
4. **Validated defaults**: Keep `slice_min_chars=16000`, `slice_neighbor_window=1`, and `thinking_level="low"` unless benchmark evidence justifies changing them.
5. **No hardcoded secrets**: Never log or print `GEMINI_API_KEY`.
