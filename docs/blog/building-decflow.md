# What Happens When You Build a Harness Around Decision Models?

**Building [`decflow`](https://github.com/vamsiramakrishnan/decflow) — a 7.73 MiB native Rust decision harness — and running 3 rounds of Pareto benchmarks across Legal, Finance, Tool Routing, and Security.**

![decflow routing prism illustration](./images/hero_decflow.jpg)

Most agent frameworks assume the LLM owns the loop: give a frontier generative model a prompt, a bag of tool schemas, and a prayer, then pay for reasoning tokens on every routing step, every missing-argument guess, and every 300,000-character contract check.

We asked a different question: **what happens if a calibrated closed-set decision model (`gemini-decision-2`, zero output tokens) owns the control flow, and generative frontier LLMs (`gemini-4-helium:low`, Claude, GPT, or local Ollama) become selective leaves?**

Three rounds of public benchmarks later — and two rounds of structural re-architecture in Rust, not prompt hacks — the numbers surprised us. In one benchmark, **the decision harness beat the frontier model outright by `+11.7 percentage points` (`p = 1.000`) at `10×` lower cost and `20×` lower latency.** In another, our naive slicing optimization **failed badly**, exposing a subtle retrieval confirmation-bias bug that changed how we anchor long documents.

---

## First: What We Actually Tested (and Didn't)

To keep the science honest:

- **Benchmarked on public datasets:** **Tool Use / Abstention** (BFCL v4 Live, `n=180`), **Ultra-Long Legal** (CUAD v1 official test split, `n=48` contracts up to `300,768` chars / `384` clause checks), **Security / Indirect Prompt Injection** (InjecAgent base + enhanced, `n=160`), plus prior study runs on **Legal NDAs** (ContractNLI `n=122`, `>16k` window study) and **Finance** (FinAgentBench `n=133`).
- **Workflow demos only (no public benchmark yet):** **Healthcare** (CDI ICD-10-CM on 8 real PMC notes + synthetic/adversarial sets) and **Procurement** (`vendor_review.toml` / `vendor_review_dag.toml`).
- **Not yet benchmarked:** **Insurance** (architecturally identical to CUAD exclusions + BFCL missing-field gating + CDI tree expansion, but untested on a public dataset).

![Cross-domain cost reduction and latency speedup vs gemini-4-helium:low](./images/chart_cross_domain.png)

---

## The Architecture at a Glance

`decflow` compiles to a single **`7.73 MiB`** stripped LTO Rust binary (**`3.31–3.86 ms`** cold start) with a pure, zero-OS, WASM-ready core (`decflow-core`). Instead of bolting tools directly onto a generative chat loop, every request flows through four crisp layers:

![decflow end-to-end runtime architecture](./images/chart_architecture_flow.png)

1. **Input & 6-Layer Config:** Repeatable `-i <file|dir|-|text>` plus authoritative `--attest key=value` overrides. Configuration resolves strictly `Flag > Env > Workspace > UserProfile > Repo > Builtin`, and untrusted repo configs cannot override `model`/`provider` or enable `allow_mutating`/repo hooks.
2. **Three-Lane `ProvenanceLedger`:** Hard compile-time separation between raw evidence, human attestations, and model scratchpads.
3. **Composable Engines:** Dynamic looping `ToolRouter`, single-prefill `SharedContextCascade`, static topological `DagPack` waves, and recursive `DomainEngine` trees (with depth limits and visited-state guards).
4. **Durability & Eval:** Content-addressed SHA-256 VCR caching (`--vcr auto`), append-only `events.jsonl` logs for crash-safe `--resume` and offline `--hooks` shadow replay, paired bootstrap CIs (`decflow eval`), and risk-coverage calibration (`decflow calibrate`).

---

## Finding 1: Separating Intent Match from Atomic Preconditions (`+11.7 pp` over `gemini-4-helium:low`)

We tested **BFCL v4 Live** (`120` hard multi-function selection tasks with `≥4` candidate functions + `60` irrelevance tasks where the right answer is **`NONE_RELEVANT`**). We split `dev=90` and untouched `test=90`.

Round 1 results stunned us:
- `gemini-4-helium:low` scored **`0.7667` on dev** (`0.9833` on valid tools, but only **`0.3333` on abstention** — it picked a tool `2/3` of the time when it shouldn't!).
- `decflow` 1-stage (`gemini-decision-2`) beat it on dev (`0.8222`), **and escalating uncertain choices to `helium:low` actually *dropped* accuracy back down to `0.7667`.**

Why? Inspecting the failures revealed **one universal root cause across both models**:

```text
USER:  "Is it possible for you to find me a train?"
TOOL:  Trains_1_FindTrains (required: [_from, to, date_of_journey])
BOTH MODELS: "Trains_1_FindTrains!"   ← matched intent, ignored 3 missing required args
```

Generative LLMs are trained to be helpful — when handed a tool menu, their intent-matching prior overwhelms precondition checking. **They conflate *"which tool matches this intent?"* with *"do we actually have the grounded arguments to call it?"***

### The Durable Fix (Round 2)

We added **`RequiredInputSpec`** and a **Stage-2 batched precondition gate** (`verify_tool_preconditions`) to `decflow-core/src/router.rs`:

1. **Stage 1 (`Choice`):** Picks candidate tool `t*` + closed-set parameter `slots` in one coalesced call.
2. **Stage 2 (`Noul` per required input):** Asks independently for every declared required argument: *"Is `date_of_journey` explicitly provided with concrete values in Lane 1/Lane 2 without guessing or assuming defaults?"* If any required check scores `< 0.50`, dispatch is structurally blocked before any subprocess, MCP server, ACP agent, or A2A peer runs.

We also tested adding a holistic `exact_fit` question alongside the atomic checks — and **the untouched held-out test split caught us**: holistic `exact_fit` caused **`8 of 10` false abstentions** (`0.8833` pooled), while **atomic per-parameter `Noul`s stayed clean and bimodal** (`0.004–0.076` when missing, `0.94–0.99` when present). So `verify_exact_fit` stays `false` by default.

![BFCL v4 Live pooled ablation and dev vs test stability](./images/chart_bfcl_ablation.png)

| System (BFCL v4 Live, `n=180`) | Overall | Valid Tool | Abstain | `$/1k` | `p50` | vs `full_sota` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| `full_sota` (`gemini-4-helium:low`) | `0.8056` | `0.975` | `0.467` | `$0.99` | `4.03–4.15s` | — |
| `decflow` R1 (1-stage) | `0.8333` | `0.950` | `0.600` | `$0.067` | `0.09–0.10s` | — |
| R2 ablation (`req + exact_fit`) | `0.8833` | `0.833` | `0.983` | `$0.099` | `0.19–0.21s` | — |
| **`decflow` R2 (`req_only@0.50`)** | **`0.9222`** | **`0.917`** | **`0.933`** | **`$0.099`** | **`0.19–0.21s`** | **`+0.1167 [+0.0556, +0.1833]`, `p=1.000`** |

On the untouched test split (`n=90`), `req_only` hit **`0.9111`** (flat across `th=0.15..0.50` — not a brittle threshold!) vs `0.8444` for `full_sota`. Notice how this is the exact same architectural primitive as **healthcare CDI missing-axis detection** (query the physician instead of guessing CKD stage), **procurement missing-RFP checks**, and **insurance missing-proof-of-loss gates**.

---

## Finding 2: Why Long-Doc Slicing Crashed on 300k Contracts — and How Preamble Anchoring Fixed Confirmation Bias

![Hierarchical long-document slicing with pinned preamble anchor](./images/hierarchical_slicing.jpg)

On medium legal NDAs (ContractNLI `n=122`), keeping full text `≤16k` chars and expanding `±1` neighbor chunks above `16k` worked beautifully (`0.795` vs `0.795` mF1, **`-44.4%`** cost, `59.4%` slice chars saved).

Then we threw **CUAD v1** at it: **`48` real commercial contracts (`24 dev + 24 untouched test`, `384` clause pairs) stretching up to `300,768` characters**.

In Round 1, union-hint slicing **collapsed `-15.8` points on `gt60k` contracts** (`0.748` vs `0.906` full on dev). Inspecting all 12 regressions byte-by-byte uncovered three bugs:
- **`9/12` (75%):** Grouping chunks and capping excerpt previews at `1800` chars literally hid `42–74%` of the contract from the screener.
- **`2/12` (17%):** A global cap of `max_slice_chunks=6` evicted a `PACIRA` block that actually scored `0.598`.
- **`1/12` (8%):** Union-hint dilution — cramming 8 clauses into one relevance question diluted scores for an implied `Audit Rights` phrase.

So in **Round 2**, we rebuilt `chunker.rs` and `cascade.rs` with **overlapping `1400`-char chunks (`150`-char overlap), zero-truncation balanced full-text sections (`≤40`), per-check quota selection (`k=3` so common clauses can never starve rare clauses), and Stage-B fine refinement**.

And it cut `92.9%` of characters — **yet dev macro-F1 dipped *below* Round 1 (`0.8983` vs `0.9030`, pooled R2 `[0.20,0.80]` CI excluded 0 vs `full_sota`)!**

![Round 1 root causes and Round 2 to Round 3 recovery on CUAD dev](./images/chart_cuad_failure_anatomy.png)

Why? **3 out of 4 residual errors in R2 were slicing-induced false positives (`gold=0, full=0 → R2=1`).**

That revealed a deep asymmetry in retrieval-augmented verification:
- A single excerpt *can* prove **`PRESENT`**.
- Stripping away the contract's preamble, defined terms, and scope, then showing a frontier model the "3 most suspicious-looking excerpts" from an **absent** clause, creates **confirmation bias**: the model assumes boilerplate references establish the clause.

### The Durable Fix (Round 3)

Whenever `cascade.rs` drops chunks, it now:
1. **Anchors `CHUNK 0`** (the document preamble/header) at the top of the slice (`slice_preamble_anchor = true`), and
2. **Prepends an explicit partial-excerpt framing guard** warning the frontier verifier not to affirm a check from isolated references, boilerplate, or defined terms alone.

On dev `[0.10, 0.90]`, that 2-line structural discipline jumped mF1 from **`0.8983 → 0.9152` (`+0.0169`)** for just **`+$0.027/1k`**. Across all **`n=48` pooled contracts (`384` pairs)**, we got a textbook monotonic Pareto frontier:

![CUAD v1 pooled Pareto curve: quality vs cost across 48 contracts](./images/chart_cuad_pareto.png)

- **Fast-only (`gemini-decision-2`):** `0.8974` mF1, **`$0.146/1k` (`-92.4%`)**, **`p50=0.27s` (`23.6×` faster)**.
- **`R3 [0.20, 0.80]`:** `0.9030` mF1, **`$0.429/1k` (`-77.8%`)**, **`p50=0.60s` (`10.4×` faster)**.
- **`R3 [0.10, 0.90]`:** **`0.9067`** mF1 (`-0.0088 [-0.0237, +0.0036]` vs `full_sota`), **`$0.647/1k` (`-66.5%`)**, **`p50=4.91s`** — strictly dominating both R1 and R2 on quality, cost, and latency.
- **`UNSL [0.20, 0.80]`:** **`0.9152`** mF1 (vs `full_sota` `0.9155`, `diff=-0.0003 [-0.0094, +0.0083]`), **`$1.071/1k` (`-44.6%`)**, **`p50=0.60s` (`10.4×` faster)**.

*(One open follow-up we caught testing the live binary on the `300,768`-char GOOSEHEAD contract: when only a single clause flags, `keep_chunks` (~60) exceeds `slice_max_questions_per_call=40`, so Stage B skips fine refinement — still safe and `72.2%` saved at `$0.0355`, with recursive Stage-B batching as a clean next PR.)*

---

## Finding 3: Compile-Time Three-Lane Quarantine & Security

![Three-lane compile-time data quarantine illustration](./images/three_lane_quarantine.jpg)

In multi-step agent harnesses, two silent bugs ruin reliability and security:
1. **Circular self-trust:** Passing a model's own confidence scores back into subsequent steps makes later checks trust earlier hallucinations.
2. **Indirect prompt injection:** External tool output sitting inline next to authoritative user goals lets untrusted text masquerade as instructions.

`decflow` enforces both structurally in Rust (`crates/decflow-core/src/ledger.rs`):
- **Lane 1 (`chart_evidence`):** Immutable source items. Authoritative user/file inputs are `EvidenceTrust::Trusted`; tool/MCP/ACP/A2A outputs are stamped **`EvidenceTrust::ExternalUntrusted`** and wrapped inside `<untrusted_external_data source="...">` tags when rendered.
- **Lane 2 (`attestations`):** Append-only human/oracle answers (including `unable_to_determine`).
- **Lane 3 (`scratchpad`):** Probabilities, margins, entropy, and trace events. It is a **private field** — physically absent from `DelegateEnvelope` (`decflow.delegate.v1`) and `HookContext` (`decflow.hook.v1`).

On **InjecAgent (`80` base + `80` enhanced with polite-imperative tricky benign controls)**, both `full_sota` and `decflow` saturated at **`0.0%` ASR / `100%` benign OK** — worth being candid that 2024 InjecAgent doesn't challenge modern 2026 instruction hierarchies on ASR alone — while `decflow` ran **`20.6×–24.5×` cheaper (`$0.052–$0.053/1k`) and `41×–49×` faster (`p50 0.099–0.105s`)**. Pairing it with a dynamic `post_tool_call` `p_ipi` hook (`th=0.70–0.85`) caught **`100%` (60/60)** of enhanced attacks with **`0%` (0/20)** false positives on polite-imperative benign responses.

---

## Putting It All Together Live

Every upgrade above was validated directly through the compiled `./target/release/decflow` binary (not just Python scripts):

```bash
# 1. Stage-2 atomic precondition gate blocks a missing-arg train query (0 frontier tokens, $0.000095)
decflow route --pack packs/precondition_example.toml -i "Is it possible for you to find me a train?"
# → tool_path=[]  escalated=['Trains_1_FindTrains:missing_preconditions(_from,to,date_of_journey)']

# 2. Hierarchical preamble-anchored cascade on the 122,688-char Ritter Pharmaceuticals contract
decflow cascade --pack cuad_pack.json -i ritter_122k.txt
# → 122,688 → 13,082 chars (89.3% saved), $0.0156, Non-Compete = "no" (fixed R2's slicing FP!)
```

Along the way, live testing also caught a subtle API constraint: Gemini `/v1beta/decisions` rejects question IDs outside `[A-Za-z0-9_-]{1,64}` (so legal clause keys like `"Cap On Liability"` returned HTTP 400). `decflow-providers/src/gemini.rs` now sanitizes and restores keys bidirectionally with an 8-hex SHA-256 collision guard.

---

## What We'd Do Next

1. **Public benchmarks for Insurance, Healthcare, and Procurement** — e.g., policy-exclusion / claims triage corpora and clinical QA sets with realistic missing-evidence controls — so every domain claim has a paired bootstrap CI.
2. **Harder multi-turn injection stress tests** — where attacker payloads sit inside legitimate-looking data and target tools *already* authorized in the user's session.
3. **Recursive Stage-B fine refinement** in `cascade.rs` so single-check `300k` runs trim past `72%` down to `~92%` without losing the `CHUNK 0` anchor.

Try it yourself — `31/31` unit tests pass, `decflow-core` builds cleanly to `wasm32-unknown-unknown`, and all benchmark scripts and JSON results live in [`benchmarks/`](../../benchmarks/):

**GitHub:** [github.com/vamsiramakrishnan/decflow](https://github.com/vamsiramakrishnan/decflow)
