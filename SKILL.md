---
name: decflow
description: Sort, filter or label text and pictures by meaning with `decflow is`, `pick` and `tag`. Also runs decision packs, routers and agents (`ask`, `chat`, `config`, `profile`, `init`, `decide`, `cascade`, `dag`, `route`, `replay`, `eval`, `calibrate`, `run`, `mcp`, `a2a`, `acp`, `serve`, `sessions`, `status`, `doctor`, `check`, `schema`) with shell-first interactive config, multi-LLM routing (Gemini, OpenAI/Ollama/vLLM, Anthropic), ADK A2A v1.0/v0.3 & MCP Streamable HTTP SSE, dynamic hooks (`--hooks`), closed-set slots, SHA-256 VCR (`--vcr`), multi-input (`-i`), and Lane-2 `--attest`.
---

# decflow

Ask a question about text, PDFs, pictures, sound or video, get a label. Reach for these first:

```sh
decflow "which of these need an answer today?" mail/*.txt      # picks one of the commands below by itself, and says which
git diff | decflow is "changes how people log in"            # yes or no; exit 0 yes, 1 no, 2 error
decflow draft "which team, how urgent?" sample.txt > triage.toml    # a pack from plain words, for tag
decflow is "asks for a refund" --lines tickets.txt           # prints the lines that are yes
decflow pick "What is this?" "invoice,receipt=proof of payment" scans/*.png  # label, tab, item
decflow tag triage.toml --lines tickets.jsonl                # adds the answers of a pack to each record
decflow is "Is this urgent?" https://github.com/acme/app/issues/412   # a link can stand for a file (gh, connected MCP servers, web)
decflow sharpen triage.toml mail/*.txt > better.toml         # no labels: finds what the questions leave open and asks the user (answers on stdin)
decflow teach triage.toml mail.txt team=billing              # keep a correction; `decflow teach triage.toml` improves the pack from them
decflow "fix the date bug" --allow-mutating --check "cargo test"   # works through connected tools and agents (`decflow acp add claude`)
```

stdout holds results only. `--json` gives one JSON line per item, in order. `--jobs` sets how many run at once (16), `--batch 10` judges ten short texts per call. Folders work as files do. Before a big pile use `--estimate`. A stopped run continues if you run it again. `--where` shows the line behind each answer.
Ask about one thing per question, and say what counts as yes.

For everything else there is:

```bash
decflow                                       # launches shell-first interactive REPL on a TTY
decflow config list                           # shows resolved 6-layer precedence + trust status
decflow config set frontier_model claude-sonnet-4-5
decflow config trust                          # trust workspace .decflow.toml
decflow init adk -o adk.toml && decflow init acp -o acp.toml && decflow init llm -o llm.toml
cat diff.txt | decflow ask "Summarize risks" --model gemini-4-helium
decflow ask "Critique" -i src/main.rs --provider openai --url http://127.0.0.1:11434/v1 --model ollama/llama3.3
decflow route --pack packs/vendor_review.toml --hooks packs/hooks_example.toml -i nda.txt -i pricing.csv --attest approved=yes --session s1
decflow replay s1 --pack vendor_review --hooks packs/hooks_example.toml
decflow dag --pack packs/vendor_review_dag.toml -i nda.txt --vcr auto
decflow eval --pack packs/vendor_review_dag.toml --dataset data.jsonl --vcr auto
decflow eval --pack p.toml --dataset data.jsonl --rows-out rows.jsonl       # which questions are wrong, and where
decflow refine --pack p.toml --dataset train.jsonl --out better.toml       # repair the worst questions from labels
decflow eval --pack better.toml --dataset train.jsonl --target-error 0.05 --pack-out tuned.toml
decflow calibrate --dataset scores.jsonl --steps 40
decflow mcp list --url http://127.0.0.1:8080/mcp --mode stateless
decflow a2a card http://127.0.0.1:8001
decflow serve --hooks packs/hooks_example.toml
```

## Writing a Pack for a New Task
For plain questions about single items, `decflow draft` writes it. For branches or tools, write it yourself.
Write the pack once for each kind of task, not for each input.
1. Pick the kind. `cascade`: every question is always asked. `dag`: some questions depend on earlier answers. `router`: there are tools to run.
2. Read its fields with `decflow schema dag` (or `cascade`, `router`, `domain`) and write the file as TOML or JSON.
3. Fix what `decflow check --pack p.toml` reports. It calls no model.
   A router pack runs programs: read its `cmd`, `command` and `allow_mutating` before you run one that a model wrote.
4. Run `decflow eval` on labelled examples. Keep the pack only if it beats a simpler one.

## Guardrails & Verified Defaults
- `DelegateEnvelope` (`decflow.delegate.v1`) never contains Lane 3 (`scratchpad`, scores, probabilities, or traces) across `subprocess`, `bash`, `mcp`, `acp`, `a2a`, or hooks (`decflow.hook.v1`).
- Tool outputs are stamped `EvidenceTrust::ExternalUntrusted` and rendered inside `<untrusted_external_data>` blocks in Lane 1. Model-written results are `EvidenceTrust::ModelDerived` and rendered inside `<model_derived>` blocks.
- Stage-2 `required_inputs` precondition checks (atomic per-parameter `Noul`s, `verify_exact_fit = false` default) prevent over-dispatch and argument fabrication when inputs are missing.
- Long-doc cascades (`>16k` chars) use overlapping chunks, zero-truncation balanced sections, per-check quota selection, `CHUNK 0` preamble anchoring, and a partial-excerpt confirmation-bias guard; `gemini.rs` sanitizes question IDs to `[A-Za-z0-9_-]{1,64}`.
- If the frontier gives no valid answer for a flagged check, `final_value` is `unresolved` with an `unresolved_reason`; it is listed in `unresolved_checks` (cascade) or `unresolved` (DAG). `fast_value` is only the fast tier's guess. A `decision_pack` hook with an unresolved check denies or escalates.
- `--resume` re-runs an interrupted idempotent tool under its original `execution_id`. An interrupted non-idempotent tool, or tool output a `post_tool_call` hook escalated, stops the resumed run and is listed in `escalated`.
- Never give `refine` or `--target-error` the data you will use for the final test. Read the pack `refine` writes before using it.
- A check the decision model does not answer is escalated. It is never read as "no".
- Permissions are dynamically definable via fail-closed lifecycle hooks (`pre_tool_call`, `on_permission_request`, `post_tool_call`, `pre_stop`, `on_step`).
- `.decflow.toml` cannot override `model`/`provider` and cannot enable `allow_mutating` or repo hooks until `decflow config trust`.
- Plaintext secrets are rejected by `ConfigStore`; store only env var names in `auth_env`.
