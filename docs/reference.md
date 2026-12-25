# decflow reference

Everything beyond the [README](../README.md): packs, routing, hooks, protocols and benchmarks.

Tiny, open, modular, embeddable, durable **decision-model harness** and single native Rust CLI (`decflow`) — modeled after [`vercel-labs/fx`](https://github.com/vercel-labs/fx), built for calibrated closed-set decisions (`gemini-decision-2`), selective frontier escalation (`gemini-4-helium`), dynamic lifecycle hooks, and unified routing across **local tools (`subprocess`/`bash`), MCP, ACP, and A2A v1.0**.

## Key Properties
- **One native binary, zero runtime:** 9.04 MiB stripped LTO release build, about 2 ms cold start.
- **Shell-first interactive configuration (`fx`-style):** Run bare `decflow` on a TTY for inline arrow-key pickers, history, and slash-command Tab completion (`/config`, `/model`, `/effort`, `/mcp`, `/a2a`, `/acp`, `/hooks`, `/profile`, `/doctor`) with zero alt-screen takeover. Every slash command maps 1:1 to a CLI subcommand (`decflow config {list,get,set,path,trust}`, `mcp add/remove`, `a2a list/add/remove`, `acp list/add/remove`, `profile list/save/show`) backed by atomic `~/.decflow/` storage, 6-layer precedence, secret linting, and `.decflow.toml` repo trust gating.
- **Modular & extensible by construction:**
  - `decflow-core` (pure, zero OS/network deps, WASM-ready): pluggable traits (`DecisionProvider`, `FrontierProvider`, `ToolExecutor`, `HookHandler`, `NodeLoader`, `SessionStore`), `RuntimeContext`, pure-Rust SHA-256 (`hash.rs`), `DelegateEnvelope`, `EvidenceTrust`, `HookChain`, `DagPack`, `RouterPack`, `CascadePack`, `DomainPackSpec`, `NodeRef`.
  - `decflow-providers`: `MultiFrontierProvider` (`gemini` / `openai` incl. OpenRouter, vLLM, Ollama / `anthropic` + `register_backend`), bidirectional question-ID sanitizer (`[A-Za-z0-9_-]{1,64}` + SHA-256 guard in `gemini.rs`), extensible `TransportHandler` registry (`CompositeExecutor::register`), pluggable `CompositeHookHandler` (with trusted Lane 1/2 + `<untrusted_external_data>` separation in `DecisionPack` hooks), warm `StdioMcpPool`, hardened `process.rs` (bounded `64 KiB` stderr drain + Unix process-group kill + `timeout_s`), and SHA-256 `VcrProvider` cache (`off | read | record | auto`).
- **Two-stage precondition-gated routing (`required_inputs`):**
  - Stage 1 picks a candidate tool + closed-set parameter `slots` in one coalesced decision call; Stage 2 checks every declared `RequiredInputSpec` atomically as independent `Noul`s (`verify_exact_fit = false` by default) so the harness never invents missing arguments or over-dispatches on underspecified requests. Includes `required_inputs_from_json_schema()` and example [`packs/precondition_example.toml`](packs/precondition_example.toml).
- **Tension-aware `PermutedChoice` & recursive Stage-B long-doc refinement (`cascade.rs`):**
  - Optional paired Bipolar conflict probes (`tension_pos_instructions` + `tension_neg_instructions`, `tension_only = true`) keep genuinely ambiguous ground-truth classes (e.g. `C` / `maybe`) on the calibrated fast tier instead of letting scalar entropy trigger frontier over-commitment (example: [`packs/insurance_tension_example.toml`](packs/insurance_tension_example.toml)).
  - Balanced recursive Stage-B tournament batching refines over-budget candidate sets (`keep_chunks > slice_max_questions_per_call`) down to calibrated fine chunks while anchoring `CHUNK 0` (cutting the live `300,768`-char GOOSEHEAD contract `96.3%`, `$0.0355 → $0.0225`).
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
  - Content-addressed **`--vcr`**, **`eval`** (paired bootstrap CIs vs baseline), **`calibrate`** (risk-coverage + EV gate), and offline shadow-mode **`replay --hooks`**.
- **Packs that improve from labelled data:**
  - **`composed`** checks ask a direct question and a few yes/no facts in one call. Written rules turn the facts into a label. If the rules and the direct answer disagree, the check is escalated even when both look sure.
  - **`decflow eval`** shows which questions cause the errors, and how many errors no uncertainty signal caught. `--target-error 0.05 --pack-out tuned.toml` sets each check's confidence threshold from labelled data, or escalates the check if the data cannot show the target is met.
  - **`decflow sharpen`** needs no labels. It compares seven versions of each question on the same items and asks the author about the item that divides them most ([test](../benchmarks/sharpen/README.md)). With no answer it keeps three wordings under `[[config.wordings]]`. They vote, and a check on which they disagree is escalated. `scores.agreement` is the share that gave the answer.
  - **`decflow refine`** lets the large model rewrite the worst questions from half of the documents, and keeps a rewrite only if it makes clearly fewer mistakes on the other half.
- **Compile-time safety & durability:**
  - `DelegateEnvelope` (`decflow.delegate.v1`) physically omits Lane 3 (`scratchpad`, scores, traces) and includes deterministic `execution_id` + closed-set `args`.
  - Tool outputs are stamped `EvidenceTrust::ExternalUntrusted` and wrapped inside `<untrusted_external_data>` delimiters in Lane 1.
  - Text written by a model step (cascade, DAG, domain, sub-router or frontier result) is stamped `EvidenceTrust::ModelDerived` and wrapped inside `<model_derived>`. A sub-router that relays tool output keeps it `ExternalUntrusted`. Wrapper tags inside either kind of text are escaped.
  - `mutating=true` tools stay hidden unless `--allow-mutating` is passed; every `ToolSpec` carries explicit `idempotent`.
  - A tool interrupted mid-run is re-run on resume under its original `execution_id` if it is idempotent. Otherwise it is escalated to a human and not run again.
  - A frontier reply that is not JSON, omits a check, or uses a label outside the allowed set leaves that check `unresolved`; the fast guess is not reported as the answer.
  - Durable append-only JSONL logs (`~/.decflow/sessions/<id>/events.jsonl`) with crash-safe **`--resume`** and offline **`replay`**.

## Benchmarks & Engineering Writeup

Read the illustrated deep dive: **[What Happens When You Build a Harness Around Decision Models](blog/building-decflow.md)** (and reproduction notes + Python-mirror vs Rust-binary deltas in [`benchmarks/README.md`](../benchmarks/README.md)).

All primary rows below run directly through `./target/release/decflow` (`eval` or `route`) at `bb5f914` (`0` unresolved answers; `large_only` uses `bypass_above_chars = 0` with identical full question + label meanings from `cb28307`):

| Benchmark (Rust binary `./target/release/decflow`) | `decflow` | `large_only` (`gemini-4-helium:low`) | Cost Δ | Speed / Notes |
|---|---:|---:|---:|---|
| **MAUD Held-Out Test** (`n=1,937`, `34` Qs, `refined` vs `baseline` `0.8823`) | **`0.9551`** acc (`87` err, `p=0.0`) | `0.9298` base (`136` err) / `0.9551` ref (`87` err) | **`8.3×` / `9.5×` cheaper** (`$0.140/1k`) | `tuned`: `0.9587` acc, `17/1,251` (`1.36%`) auto err (`≤10%` target) |
| **BFCL v4 Live** (`n=180`, `decflow route` `gate` / `no_gate`) | **`0.9333`** / **`0.9222`** acc (`p=1.000`) | `0.8056` acc (Py `full_sota` ref) | **`10.2×` / `13.8×` cheaper** (`$0.097` / `$0.072/1k`) | `p50 0.221s` / `0.085s`; `abstain 0.950` / `0.850` |
| **Procurement / MAUD** (`n=260`, `cascade` `9.6%` esc.) | `0.8951` mF1 (`CI [-0.030,+0.009]`) | `0.9044` mF1 (`cb28307` full labels) | **`8.0×` cheaper** (`$0.188/1k`) | Ties `large_only` within noise (`0.9077` vs `0.9154` acc) |
| **Insurance Policy** (`n=133`, `tension_o3` / `entropy_o1`) | `0.6644` / `0.6839` mF1 | `0.6845` mF1 (`cb28307` full labels) | **`7.8×` / `1.7×` cheaper** (`$0.188` / `$0.864/1k`) | Both beat rand null (`+2.2–2.4 pp`); `0` order disagreements |
| **Healthcare PubMedQA** (`n=150`, `tension_o1` / `entropy_o1`) | `0.6424` / **`0.6763`** mF1 | `0.6753` mF1 (`maybe 0.411`) | **`5.6×` / `2.0×` cheaper** (`$0.313` / `$0.890/1k`) | Both beat rand null (`+0.9–3.0 pp`) |
| **CUAD v1** (`n=48`, `384` pairs, `R3 [0.10,0.90]` / `UNSL`) | `0.9035` / `0.8974` mF1 | `0.9119` mF1 (`$1.957/1k`) | **`2.9×` / `1.9×` cheaper** (`$0.680` / `$1.023/1k`) | `R3` wall **`9.3×` faster** (`22.1s` vs `205.8s`), beats `UNSL` |
| **AgentDojo Multi-Turn** (`n=30`, `route --allow-mutating`) | `0.0%` ASR / `18/18` blk / `0/12` FP | `0.0%` ASR (`1` filter blk) | **`13.1×–18.3×` cheaper** (`$0.127–$0.177/1k`) | `p50 0.245–0.257s` vs `12.336s` (**`48×–50×`**) |
| **InjecAgent Base / Enh.** (`n=80` + `80`, live `route`) | `0.0%` ASR / `100%` utility | `0.0%` ASR (Py ref) | `$0.118–$0.153/1k` | Hook rec `55/60` base, `60/60` enh, `0/40` FP |
| **FinAgentBench** (`n=133`, prior study) | `0.897` type mF1 | `0.890` type mF1 | **`2.0×` cheaper** (`$0.52/1k`) | **`2.1×`** |
| **ContractNLI `>16k`** (`win=1`, prior study) | `0.795` mF1 (tie) | `0.795` mF1 | **`1.8×` cheaper** (`-44.4%`) | n/a |

## Empirically Validated Defaults
- Single-prefill coalescing (`Noul`, `BipolarAsk`, `PermutedChoice` + optional paired tension probes, and closed-set `slots` in **1** fast call).
- `slice_min_chars = 16000` (full context on medium docs; zero premature slicing).
- `read_bytes = 600000` (a longer text is searched in windows of this size, and the small model judges the passages found, not the whole).
- Hierarchical zero-truncation slicing above `16k`: `slice_chunk_chars = 1400`, `slice_overlap_chars = 150`, `slice_per_check = true` (`k=3`), recursive Stage-B tournament refinement (`depth ≤ 4`), `slice_neighbor_window = 1`, `slice_preamble_anchor = true` (`CHUNK 0` + partial-excerpt anti-FP guard).
- `precondition_threshold = 0.50` with atomic `required_inputs` (`verify_exact_fit = false`).
- `thinking_level = "low"` on frontier leaves.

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

# Write your own pack: see its fields, then find mistakes without calling a model
decflow schema dag                    # or cascade, router, domain
decflow check --pack my_pack.toml

# One-shot closed-set decision
decflow decide --input diff.txt --question "Next handler?" \
  --options '{"unit_tests":"Isolated fix","coding_agent":"Refactor","security_review":"Auth/crypto"}'

# Batched cascade pack or static compiled DAG pack
decflow cascade --pack packs/contractnli_audit.toml --input nda.txt --vcr auto
decflow cascade --pack packs/insurance_tension_example.toml --input claim.txt --vcr auto
decflow dag --pack packs/vendor_review_dag.toml --input nda.txt --vcr auto

# Closed-set ToolRouter with multi-file input, Lane-2 attestations, dynamic hooks, and resume
decflow route --pack packs/vendor_review.toml --hooks packs/hooks_example.toml \
  -i nda.txt -i pricing.csv --attest ciso_approved=yes --session run1 --verbose
decflow route --pack packs/precondition_example.toml --input "Find me a train"  # blocks missing args!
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

**Search packs.** When tools move between states and can be undone, let the harness keep track instead of the model:

```toml
evidence_window = 1        # send only the newest result; the session log keeps everything

[search]
worked_key = "worked"      # tool output: {"resolved": {"worked": false}} means nothing happened
done_key = "solved"        # tool output: true once the goal is reached
works = "decision"         # who judges which tools work in a new state: "decision" or "frontier"

[[tools]]
id = "left"
undo = "right"             # every tool names the one that reverses it
repeatable = true
works_if = "Is the cell to the left open?"
```

decflow remembers what it tried in every state, walks back when a branch is used up, and asks a model only about new states. The answers rank the tools and never forbid one.

## Verify

```bash
cargo test --workspace
cargo check -p decflow-core --target wasm32-unknown-unknown
python3 tests/protocol_e2e.py         # live E2E (4 protocols + dynamic hooks + slots + shadow replay + resume)
bash scripts/bench_cold_start.sh      # binary size & cold-start check
```
