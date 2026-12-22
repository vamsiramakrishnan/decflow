# decflow

Tiny, open, embeddable, durable **decision-model harness** and single native Rust CLI (`decflow`) — modeled after [`vercel-labs/fx`](https://github.com/vercel-labs/fx), built for calibrated closed-set decisions (`gemini-decision-2`), selective frontier escalation (`gemini-4-helium`), and unified routing across **local tools (`exec`/`bash`), MCP, ACP, and A2A v1.0**.

## Key Properties
- **One native binary, zero runtime:** **`4.92 MiB`** stripped LTO release build, **`2.78–2.94 ms`** cold start (`status --json` / `schema` / `--help`).
- **One closed-set seam for every downstream protocol:** `ToolRouter` picks a `ToolSpec` ID (`gemini-decision-2`, 0 output tokens), and `CompositeExecutor` dispatches uniformly across:
  - **`subprocess`** (`shell=false` binary receiving `decflow.delegate.v1` JSON)
  - **`bash`** (explicit `/bin/bash -c` command with `DECFLOW_INPUT_ID` + stdin envelope)
  - **`mcp`** (stdio & Streamable HTTP — both stateless **`2026-07-28`** and legacy **`2025-11-25`** handshakes)
  - **`acp`** (bidirectional stdio JSON-RPC 2.0 driving `fx acp`, `gemini --acp`, Claude Code, Codex, etc.; gates `session/request_permission` and `fs/write_text_file` directly against `allow_mutating`)
  - **`a2a`** (Agent2Agent v1.0 HTTP JSON-RPC `message/send` + `/.well-known/agent-card.json` discovery)
  - **`self_recurse`** (nested `CascadePack`), **`frontier_llm`**, **`stop`**, **`escalate_human`**
- **Compile-time safety & durability:**
  - `DelegateEnvelope` (`decflow.delegate.v1`) physically omits Lane 3 (`scratchpad`, scores, traces) — zero leakage across all protocols.
  - `mutating=true` tools stay hidden unless `--allow-mutating` is passed; every `ToolSpec` carries explicit `idempotent`.
  - Durable append-only JSONL logs (`~/.decflow/sessions/<id>/events.jsonl`) with crash-safe **`--resume`** and zero-network offline **`replay`**.
- **WASM-ready pure kernel:** `decflow-core` passes `cargo check -p decflow-core --target wasm32-unknown-unknown`.

## Empirically Validated Defaults
- Single-prefill coalescing (`Noul`, `BipolarAsk`, `PermutedChoice` in **1** fast call).
- `slice_min_chars = 16000` (full context on medium docs; zero premature slicing).
- `slice_neighbor_window = 1` (`±1` adjacent chunk expansion on `>16k` docs preserves definitions/carve-outs).
- `thinking_level = "low"` on frontier leaves (halves reasoning tokens without losing structured F1).

## CLI Surfaces

```bash
# Health, status, schema
decflow status --json
decflow doctor --live --json
decflow schema

# One-shot closed-set decision
decflow decide --input diff.txt --question "Next handler?" \
  --options '{"unit_tests":"Isolated fix","coding_agent":"Refactor","security_review":"Auth/crypto"}'

# Batched cascade pack (BipolarAsk/PermutedChoice + neighbor-window sliced escalation)
decflow cascade --pack packs/contractnli_audit.toml --input nda.txt

# Closed-set ToolRouter across bash, subprocess, MCP, ACP, A2A, self_recurse, frontier_llm
decflow route --pack packs/vendor_review.toml --input packet.txt --session run1 --verbose
decflow route --pack packs/vendor_review.toml --input packet.txt --resume run1
decflow replay run1 --pack vendor_review

# Protocol inspection
decflow mcp list --url http://127.0.0.1:8080/mcp --mode stateless
decflow mcp list --cmd python3 --cmd server.py --mode legacy
decflow a2a card http://127.0.0.1:8081

# Recursive rule-graph engine (3-way VoI gate)
decflow run --pack packs/cdi_icd10.toml --input note.txt

# Warm stdio JSON-RPC 2.0 server (ACP-style)
decflow serve

# Durable session logs
decflow sessions list --json
decflow sessions show <session_id>
```

## Install & Verify

```bash
bash setup.sh                         # builds & installs to ~/.local/bin/decflow
cargo test --workspace                # unit tests
cargo check -p decflow-core --target wasm32-unknown-unknown
python3 tests/protocol_e2e.py         # live E2E wire tests (ACP + A2A + MCP + bash + replay + resume)
bash scripts/bench_cold_start.sh      # binary size & cold-start check
```

## License
Apache-2.0 — see [LICENSE](LICENSE).
