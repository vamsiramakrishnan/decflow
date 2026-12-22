# decflow

Tiny, open, modular, embeddable, durable **decision-model harness** and single native Rust CLI (`decflow`) — modeled after [`vercel-labs/fx`](https://github.com/vercel-labs/fx), built for calibrated closed-set decisions (`gemini-decision-2`), selective frontier escalation (`gemini-4-helium`), dynamic lifecycle hooks, and unified routing across **local tools (`subprocess`/`bash`), MCP, ACP, and A2A v1.0**.

## Key Properties
- **One native binary, zero runtime:** **`7.58 MiB`** stripped LTO release build, **`3.33–3.82 ms`** cold start (`schema` / `status --json` / `--help`).
- **Shell-first interactive configuration (`fx`-style):** Run bare `decflow` on a TTY for inline arrow-key pickers, history, and slash-command Tab completion (`/config`, `/model`, `/effort`, `/mcp`, `/a2a`, `/acp`, `/hooks`, `/profile`, `/doctor`) with zero alt-screen takeover. Every slash command maps 1:1 to a CLI subcommand (`decflow config {list,get,set,path,trust}`, `mcp add/remove`, `a2a list/add/remove`, `acp list/add/remove`, `profile list/save/show`) backed by atomic `~/.decflow/` storage, 6-layer precedence, secret linting, and `.decflow.toml` repo trust gating.
- **Modular & extensible by construction:**
  - `decflow-core` (pure, zero OS/network deps, WASM-ready): pluggable traits (`DecisionProvider`, `FrontierProvider`, `ToolExecutor`, `HookHandler`, `NodeLoader`, `SessionStore`), `RuntimeContext`, pure-Rust SHA-256 (`hash.rs`), `DelegateEnvelope`, `HookChain`, `DagPack`, `RouterPack`, `CascadePack`, `DomainPackSpec`, `NodeRef`.
  - `decflow-providers`: `MultiFrontierProvider` (`gemini` / `openai` incl. OpenRouter, vLLM, Ollama / `anthropic` + `register_backend`), extensible `TransportHandler` registry (`CompositeExecutor::register`), pluggable `CompositeHookHandler`, warm `StdioMcpPool`, hardened `process.rs` (bounded `64 KiB` stderr drain + Unix process-group kill + `timeout_s`), and SHA-256 `VcrProvider` cache (`off | read | record | auto`).
- **Dynamic lifecycle hooks (`decflow.hook.v1`, fail-closed by default):**
  - Events: `pre_tool_call`, `on_permission_request` (ACP `session/request_permission` & `fs/write_text_file`), `post_tool_call` (redact/reject evidence before Lane 1), `pre_stop`, `on_step`.
  - Backends: `allow`, `deny`, `escalate_human`, `command` (`shell=false`), `http`, `host_rpc` (bidirectional `decflow/hook` over `decflow serve` or interactive TTY prompt in `decflow chat`), and optional user-authored `decision_pack` (`CascadePack` TOML/JSON).
  - Verdicts: `allow`, `deny`, `escalate_human`, `defer` (no hardcoded policy heuristics inside transports).
- **One closed-set seam for every downstream protocol:**
  - **`subprocess`** (`shell=false` binary receiving `decflow.delegate.v1` JSON + `DECFLOW_EXECUTION_ID`)
  - **`bash`** (explicit `/bin/bash -c` command with `DECFLOW_INPUT_ID`, `DECFLOW_EXECUTION_ID`, + stdin envelope)
  - **`mcp`** (stdio w/ warm pool & Streamable HTTP — stateless **`2026-07-28`** and legacy **`2025-11-25`**, `Accept: application/json, text/event-stream` + SSE parsing for FastMCP/ADK; merges closed-set `slots` into `arguments`)
  - **`acp`** (bidirectional stdio JSON-RPC 2.0 driving `fx acp`, `gemini --acp`, Claude Code, Codex, etc.; sends `session/cancel` on timeout; delegates permissions dynamically via `on_permission_request` hooks)
  - **`a2a`** (Google ADK & A2A **v1.0** `SendMessage` + legacy **v0.3** `message/send` auto-fallback, `contextId` session continuity, `execution_id` as `messageId`, `agent-card.json` / `agent.json` discovery)
  - **`frontier_llm`** (per-tool `model`, `llm_provider`, `url`, `auth_env` — mix Gemini, Claude, GPT, OpenRouter, vLLM, and local Ollama in one pack!)
  - **`self_recurse`** (unified `NodeRef`: `Cascade | Router | Domain | Dag` w/ depth limit & cycle detection), **`stop`**, **`escalate_human`**
- **Human-first CLI UX & flexible input ingestion:**
  - Repeatable `--input <file|dir|-|text>` (recursive directory reader, auto-detected piped stdin) + `--attest key=value` (Lane-2 authoritative human answers).
  - **`decflow ask`**, **`decflow chat`** (interactive REPL with `/file`, `/attest`, `/trace`, TTY hook approvals), and **`decflow init adk|acp|llm|hooks|dag`**.
- **Advanced execution & evaluation modes:**
  - Static compiled **`dag`** mode (`DagPack`: topological wave batching, conditional `when` guards, zero router overhead).
  - Speculative **`parallel_wave`** read-only `VoI` execution (`std::thread::scope`) and append-only prefix-stable prompts.
  - Closed-set typed parameter **`slots`** (`enum`, `bool`, `score`) batched inside the same `gemini-decision-2` call.
  - Content-addressed **`--vcr`**, **`eval`** (paired bootstrap CIs vs baseline), **`calibrate`** (risk-coverage + EV gate), and offline shadow-mode **`replay --hooks`**.
- **Compile-time safety & durability:**
  - `DelegateEnvelope` (`decflow.delegate.v1`) physically omits Lane 3 (`scratchpad`, scores, traces) and includes deterministic `execution_id` + closed-set `args`.
  - `mutating=true` tools stay hidden unless `--allow-mutating` is passed; every `ToolSpec` carries explicit `idempotent`.
  - Durable append-only JSONL logs (`~/.decflow/sessions/<id>/events.jsonl`) with crash-safe **`--resume`** and offline **`replay`**.

## Empirically Validated Defaults
- Single-prefill coalescing (`Noul`, `BipolarAsk`, `PermutedChoice` in **1** fast call).
- `slice_min_chars = 16000` (full context on medium docs; zero premature slicing).
- `slice_neighbor_window = 1` (`±1` adjacent chunk expansion on `>16k` docs preserves definitions/carve-outs).
- `thinking_level = "low"` on frontier leaves (halves reasoning tokens without losing structured F1).

## CLI Surfaces

```bash
# Scaffold starter configs (ADK via A2A/MCP, ACP coding harness, multi-LLM, DAG, hooks)
decflow init adk -o adk_pack.toml
decflow init acp -o acp_pack.toml
decflow init llm -o llm_pack.toml

# Human-friendly zero-pack prompt (any LLM backend) & interactive REPL
cat diff.txt | decflow ask "Summarize risks" --model gemini-4-helium
decflow ask "Critique" -i src/main.rs --provider anthropic --model claude-sonnet-4-5
decflow ask "Draft" -i notes.md --provider openai --url http://127.0.0.1:11434/v1 --model ollama/llama3.3
decflow chat --pack acp_pack.toml --hooks packs/hooks_example.toml

# Health, status, schema
decflow status --json
decflow doctor --live --json
decflow schema

# One-shot closed-set decision
decflow decide --input diff.txt --question "Next handler?" \
  --options '{"unit_tests":"Isolated fix","coding_agent":"Refactor","security_review":"Auth/crypto"}'

# Batched cascade pack or static compiled DAG pack
decflow cascade --pack packs/contractnli_audit.toml --input nda.txt --vcr auto
decflow dag --pack packs/vendor_review_dag.toml --input nda.txt --vcr auto

# Closed-set ToolRouter with multi-file input, Lane-2 attestations, dynamic hooks, and resume
decflow route --pack packs/vendor_review.toml --hooks packs/hooks_example.toml \
  -i nda.txt -i pricing.csv --attest ciso_approved=yes --session run1 --verbose
decflow route --pack packs/vendor_review.toml --input nda.txt --resume run1
decflow replay run1 --pack vendor_review
decflow replay run1 --pack vendor_review --hooks packs/hooks_example.toml   # shadow-mode policy simulation

# Evaluation & threshold calibration
decflow eval --pack packs/vendor_review_dag.toml --dataset dataset.jsonl --vcr auto
decflow calibrate --dataset scores.jsonl --steps 40

# Protocol inspection & recursive rule-graph engine
decflow mcp list --url http://127.0.0.1:8080/mcp --mode stateless
decflow mcp list --cmd python3 --cmd server.py --mode legacy
decflow a2a card http://127.0.0.1:8001
decflow run --pack packs/cdi_icd10.toml --input note.txt

# Bidirectional stdio JSON-RPC 2.0 server (`decflow/hook` callbacks)
decflow serve --hooks packs/hooks_example.toml

# Durable session logs
decflow sessions list --json
decflow sessions show <session_id>
```

## Install & Verify

```bash
bash setup.sh                         # builds & installs to ~/.local/bin/decflow
cargo test --workspace                # 26 unit tests
cargo check -p decflow-core --target wasm32-unknown-unknown
python3 tests/protocol_e2e.py         # live E2E (4 protocols + dynamic hooks + slots + shadow replay + resume)
bash scripts/bench_cold_start.sh      # binary size & cold-start check
```

## License
Apache-2.0 — see [LICENSE](LICENSE).
