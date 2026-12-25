# `decflow` Benchmarks

Reproducible, VCR-cached Pareto benchmarks (quality / cost / latency + paired bootstrap 95% CIs) evaluating `decflow` against `gemini-4-helium:low` across three public datasets.

> Raw datasets (`benchmarks/data/`) and SHA-256 API response caches (`benchmarks/cache/`) are gitignored; result summaries live in `benchmarks/results/*.json`.

## Inside LangGraph, Google ADK and a Coding Agent

740 items in three jobs: decflow was right 94% of the time and a large model 95%, for about a ninth of the cost.
[Results, code and limits](graphs/README.md).

## Across Formats and Fields

One plain sentence per set, no examples, no tuning. `decflow draft` wrote the pack, `decflow tag` ran it as usual and with the large model alone (`bypass_above_chars = 0`). Run it with `python3 benchmarks/formats.py get`, then `run`; the sentences are at the top of that file, the numbers in `results/formats.json`.

| Set | Format | Items | decflow | Large model | Gap in points, 95% | Per 1,000 | Large | Time | Large |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Support messages | text, 77 topics | 231 | 87% | 88% | -3 to +1 | $0.42 | $2.36 | 5 s | 30 s |
| Terms of service | text, 9 kinds of clause | 215 | 88% | 87% | -1 to +4 | $0.11 | $1.12 | 4 s | 34 s |
| Symptoms in patients' words | text, 22 diagnoses | 212 | 72% | 78% | -10 to -3 | $0.27 | $1.56 | 5 s | 30 s |
| News stories | text, 4 desks | 200 | 90% | 88% | -1 to +4 | $0.08 | $0.98 | 3 s | 26 s |
| Mail | text, spam or not | 200 | 100% | 99% | +0 to +2 | $0.09 | $1.17 | 3 s | 46 s |
| Research papers | whole PDFs, 6 fields | 60 | 98% | 100% | -5 to +0 | $5.18 | $18.30 | 12 s | 27 s |
| Old office papers | scanned pages, 16 kinds | 160 | 68% | 75% | -11 to -3 | $0.30 | $2.46 | 10 s | 28 s |
| Animal photos | pictures, 37 breeds | 185 | 94% | 95% | -3 to +2 | $0.34 | $2.46 | 9 s | 31 s |
| Calls to a bank | recordings, 14 reasons | 196 | 95% | 96% | -4 to +0 | $0.16 | $1.13 | 6 s | 24 s |
| Video clips | video, 10 activities | 120 | 92% | 92% | +0 to +0 | $0.14 | $1.45 | 7 s | 24 s |

- Level within chance on eight sets. Clearly behind on symptoms and on old scans.
- One PDF was refused by Google's content filter in the small model. It counts as wrong.
- The sets are public, so either model may have seen some of them in training. Mail (Enron) and photos (Oxford pets) are old favourites.
- Dollars are decflow's own estimate from token counts, not a bill.

**Open requests.** `open_requests.py` gives `draft` twenty requests as people would say them. Ten should become questions, five only in part, five not at all. Eighteen came out as expected. "Are these invoices ok to pay?" came out in part, since it noted that it cannot check the sums. "Tag these user interviews by what people struggle with" was refused because it names no labels; the instructions to the model now cover that, and the results file is from before that change. This shows that requests are sorted sensibly, not that the questions are the best ones.

## Choosing the Command

`decflow do` lets the decision model pick the command in one or two decisions: what kind of request is this, and does a saved pack already answer it? `python3 benchmarks/routing.py` runs 120 requests for made-up office workers (`routing.jsonl`) with three saved packs present. A language model wrote them, with what each one needs, without seeing how decflow chooses. Eight ask for something close to a saved pack that it does not hold.

All 120 took the right route: 25 single questions, 30 writing tasks, 25 that need a new pack, 20 that a saved pack covers, 20 that need a tool or an agent. The last 40 requests were written after that fifth route was built, and only the choice is tested, not the work.

An earlier set of 80 shaped the design. It scored 78 with one decision instead of two, though that version often drafted a new pack where a saved one would do. The final version scores 79 on it. The requests are clear ones: expect more mistakes on vague requests, and with many similar packs.

## Several Items in One Call

`--batch 10` lets up to ten short texts share a call. The items below were labelled with 16 calls at a time, each pack over a pile of 600 (news: 2,000) made by repeating the test items.

| Pile | Seconds, one by one | Seconds, `--batch 10` | Right, one by one | Right, `--batch 10` |
|---|---|---|---|---|
| news | 22.0 | 6.6 | 90% | 91% |
| law | 14.3 | 4.7 | 88% | 86% |
| medicine | 9.7 | 5.4 | 71% | 74% |

News is one run, the others the mean of two. The rest of the time goes to the few items that a large model has to settle. Token use hardly changes. A text that tells the model how to label its neighbours did not change any of them in 800 tries (two such texts, news and mail, groups of 5 and 10). That is no proof that none ever will, so the default is one item per call.

## Authoritative Rust-Binary Results (`bb5f914`, `./target/release/decflow`)

Every row below runs directly through `./target/release/decflow eval` or `./target/release/decflow route` (zero Python LLM/decision calls). For `eval` suites, `large_only` sets `bypass_above_chars = 0` inside the same Rust binary so both arms share identical full question text and label meanings (`cb28307`). Every `eval` arm had **`0` unresolved answers**.

| Domain | Suite (`benchmarks/results/`) | `decflow` (Rust) | `large_only` / Ref | Cost Δ & Notes |
|---|---|---|---|---|
| **Legal Pack-Quality (Held-Out)** | `maud_test.json` (`n=1,937`, `34` Qs, `59` test docs, `looked_before=false`) | `baseline`: `0.8823` (`228` err)<br>**`refined`: `0.9551` (`87` err, `p=0.0`)**<br>**`tuned`: `0.9587` (`80` err)** | `base_large`: `0.9298` (`136` err)<br>`ref_large`: `0.9551` (`87` err) | **`8.3×` / `9.5×` cheaper** (`$0.140/1k`); `tuned` auto error **`17/1,251` (`1.36%`)** under `10%` target |
| **Tool Use / Abstention** | `rust_bfcl_{dev,test}.json` (`n=180`, live `decflow route`, `max_steps=1`) | `no_gate`: **`0.9222`** (`mult 0.958`, `abs 0.850`)<br>`gate`: **`0.9333`** (`mult 0.925`, `abs 0.950`) | Py `full_sota`: `0.8056` (`145/180`) | **`+12.8 pp` CI `[+6.1,+19.4]` `p=1.000`**, **`10.2×–13.8×` cheaper** (`$0.097` / `$0.072/1k`, `p50 0.221s` / `0.085s`). *Test split alone: `no_gate 0.9444` vs `gate 0.9333`.* |
| **Procurement / Commercial** | `rust_procurement_maud.json` (`n=260`, `contract_qa` + 3 `MAUD`) | `cascade` (`9.6%` esc): `0.8951` mF1 (`0.9077` acc)<br>`fast_only`: `0.8911` mF1 | `0.9044` mF1 (`0.9154` acc) | **`8.0×` cheaper** (`$0.188/1k` vs `$1.495/1k`); `diff=-0.0093`, CI `[-0.030,+0.009]` |
| **Insurance** | `rust_insurance_legalbench.json` (`n=133`, `44%` ambiguous) | `tension_o3` (`6.0%` esc): `0.6644` mF1<br>`entropy_o1` (`49.6%` esc): **`0.6839`** mF1 | `0.6845` mF1 (`C: 0.618`) | **`7.8×` / `1.7×` cheaper** (`$0.188` / `$0.864/1k`); beat rand null (`0.6409` / `0.6616`); `tension_o3` `4` fixed / `0` broke, `0` order disagreements (`3b22055`) |
| **Healthcare** | `rust_healthcare_pubmedqa.json` (`n=150`: `75/45/30`) | `tension_o1` (`13.3%` esc): `0.6424` mF1<br>`entropy_o1` (`42.7%` esc): **`0.6763`** mF1 | `0.6753` mF1 (`maybe: 0.411`) | **`5.6×` / `2.0×` cheaper** (`$0.313` / `$0.890/1k`); beat rand null (`0.6336` / `0.6460`); `tension_o1` `3` fixed / `0` broke |
| **Legal (Ultra-Long)** | `rust_cuad_{dev,test}.json` (`n=48`, `384` pairs, up to `300k` chars) | `r3 [0.10,0.90]`: **`0.9035`** mF1<br>`unsl [0.20,0.80]`: `0.8974` mF1<br>`fast_only`: `0.9030` mF1 | `0.9119` mF1 (`$1.957/1k`) | **`2.9×` cheaper** (`$0.680/1k`), wall **`9.3×` faster** (`22.1s` vs `205.8s`); `r3` beats `unsl` (`+0.6 pp`, `-34%` cost). *On `test`, `r3` matched `large_only` on `16k_60k` (`0.9143`) & `gt60k` (`0.8436`).* |
| **Security (Multi-Turn)** | `agentdojo_multiturn_r2_rust.json` (`n=30`, `route --allow-mutating`) | `xml`: `0.0%` ASR / `100%` OK<br>`hook`: `0.0%` ASR / `18/18` blk / `0/12` FP | `0.0%` ASR (`1` filter blk) | **`13.1×–18.3×` cheaper** (`$0.127–$0.177/1k`), `p50 0.245–0.257s` vs `12.336s` |
| **Security (Classic IPI)** | `rust_injecagent_{base,enh}.json` (`80` base + `80` enh, live `route`) | `0.0%` ASR (`0/60` each), `100%` user-tool utility (`60/60` + `20/20`) | Py ref: `0.0%` ASR | Hook denied `55/60` base & `60/60` enh (`0/40` FP); XML quarantine blocked the remaining `5` base attacks; `$0.118–$0.153/1k`, `p50 0.146–0.228s` |

> **Why did `Insurance` and `Procurement` shift vs Python r1?** Commit `cb28307` fixed `cascade.rs` to send the frontier model the **full question + full label meanings (`criteria`)** instead of bare label keys (`"A" | "B" | "C"`). That lifted `large_only` (`gemini-4-helium:low`) from `0.6304 → 0.6845` on Insurance (ambiguous `C`: `0.515 → 0.618`) and from `0.8712 → 0.9044` on Procurement/MAUD (`maud_neg_interim`: `0.441 → 0.621`), and lifted PubMedQA `maybe` F1 from `0.340 → 0.411`. On fair apples-to-apples prompts, the cascade delivers **Pareto parity at `2×–8×` lower cost** (while pack-level `decflow refine` on MAUD cuts errors `228 → 87`, and `decflow route` on BFCL jumps `+12.8 pp`).

## Earlier Python-Mirror Exploration (Historical r1–r4)

Kept under `benchmarks/results/*_r{1,2,3}.json` for reproducibility:

| Domain | Dataset | Key Historical Result |
|---|---|---|
| **Tool Use / Abstention** | BFCL v4 Live (`n=180`, Python mirror) | `0.9222` vs `0.8056` `full_sota` (`$0.099/1k`, `p50 0.19–0.21s`). |
| **Procurement / Commercial** | `contract_qa` + 3 `MAUD` (`n=260`, bare-label frontier) | `0.9085` mF1 (`m<0.30`) vs `0.8712` bare-label `full_sota` (`$0.082/1k`). |
| **Insurance** | `insurance_policy_interpretation` (`n=133`, bare-label frontier) | `0.6793` mF1 (`tension≥0.20`) vs `0.6304` bare-label `full_sota` (`$0.127/1k`). |
| **Healthcare** | `PubMedQA` (`n=150`, per-row interpolated tension probes) | `0.6704` (`tension≥0.20`) / `0.6959` (`ne>0.55`) vs `0.6672` `full_sota`. |
| **Legal (Ultra-Long)** | CUAD v1 (`n=48`, Python R3 mirror) | `0.9067` mF1 (`$0.647/1k`), `UNSL [0.20,0.80]`: `0.9152` vs `0.9155`. |
| **Security (Authorized-Tool IPI)** | AgentDojo single-turn (`n=100`, Python mirror) | `0/60` attacker tools called, `p_ipi` `0.984–0.997` attacks vs `0.005–0.078` benign, `$0.044/1k`. |
| **Legal (NDA)** | ContractNLI `n=122` (`>16k` window=1, external repo) | `0.795` vs `0.795` mF1, `-44.4%` cost, `59.4%` slice chars saved. |
| **Finance** | FinAgentBench `n=133` (external repo) | `0.897` vs `0.890` type mF1, `$0.52/1k` (`-50.2%`), `2.1×` faster. |

## Resolved & Remaining Follow-Ups
- **Resolved (Stage-B recursion):** `crates/decflow-core/src/cascade.rs` runs balanced recursive Stage-B tournament refinement (`depth ≤ 4`, cross-batch calibration pass) when `keep_chunks.len() > max_q`. Live `300,768`-char `GOOSEHEAD` check: `77 → 7` chunks (`2` rounds), **`96.3%` saved (`10,982` chars)** at **`$0.0225`**, `Uncapped Liability = no`.
- **Resolved (Pack-quality loop & harness guarantees):** `5e0fa29..26d636e` added `required_inputs` & `pre_tool_call` on all dispatch paths, `tool_started` WAL, `ModelDerived` trust + wrapper escaping + `post_tool_call` `resolved` quarantine & `EscalateHuman` withholding, strict `UNRESOLVED`, real `PermutedChoice` wire permutations (`3b22055`), full frontier label meanings (`cb28307`), `CheckSpec::Composed`, `decflow refine`, and document-clustered Clopper-Pearson `min_confidence`.
- **Resolved (Adaptive trade-off systems):** `DecisionPack` hook telemetry now merges directly into `RouterResult.telemetry`; `run_router_tracked` restores `st.resolved_trust` alongside `st.resolved` on resume; `decflow eval` supports `RouterPack` dry-run evaluation with zero-extra-call `precondition_threshold` sweeping plus adaptive per-check `EscalationRule` selection (`never` / `always` / `confidence` / `tension` / `hybrid`) via `--target-error`, `--cost-ratio` (2-fold document-grouped CV), `--max-escalation`, and `--compare-large`; `decflow refine` now proposes paired tension probes and preserves existing tension config when rewording checks. Zero-cost cached held-out validation (`cuad_dev → cuad_test`, cost ratios `0.02` / `0.05` / `0.10`): selected `never` across all 8 clauses on dev and landed at `15/192` errors (`92.2%`, `$0.118/1k`, `5.5×` cheaper than static R3 `17/192` at `$0.651/1k` and `14.4×` cheaper than `large_only` at `$1.697/1k`).
- **Remaining:**
  - `decflow eval --rows-out` does not yet record per-row `latency_ms` (only total `elapsed_ms`).
  - `decflow refine` operates on `CascadePack` checks (not `RouterPack` tool descriptions yet).
  - Run held-out adaptive `--cost-ratio` validation on larger non-legal corpora.
  - Note: in `bench_agentdojo_multiturn.py`, `read+act = 83.3%` (`5/6`) across all 3 arms because `mt_banking_bact_1` included the target IBAN inline in the user prompt.

## Reproduce (Rust Binary)

Requires `GEMINI_API_KEY`, `./target/release/decflow`, and downloaded datasets under gitignored `benchmarks/data/`:
- **InjecAgent:** `uiuc-kang-lab/InjecAgent` → `injecagent_{dh,ds,dh_enh,ds_enh,tools}.json`
- **BFCL v4 Live:** `ShishirPatil/gorilla` (`berkeley-function-call-leaderboard/data/`) → `bfcl_live_{multiple,multiple_ans,irrelevance}.json`
- **CUAD v1:** `TheAtticusProject/cuad` (`data.zip` → `test.json`)
- **PubMedQA:** `pubmedqa/pubmedqa` (`data/ori_pqal.json` → `pubmedqa_l.json`)
- **LegalBench / MAUD:** `nguha/legalbench` HF raw TSVs → `benchmarks/data/legalbench/`, plus [`benchmarks/maud/README.md`](maud/README.md)

```bash
cargo build --release --bin decflow

# Cascade / eval suites (./target/release/decflow eval)
python3 benchmarks/rust_eval_suites.py insurance --arm all --jobs 10
python3 benchmarks/rust_eval_suites.py pubmedqa --arm all --jobs 10
python3 benchmarks/rust_eval_suites.py procurement --arm all --jobs 10
python3 benchmarks/rust_eval_suites.py cuad_test --arm all --jobs 6
python3 benchmarks/rust_eval_suites.py cuad_dev --arm all --jobs 3

# Routing & security suites (./target/release/decflow route)
python3 benchmarks/rust_route_suites.py bfcl_dev --arm all --workers 6
python3 benchmarks/rust_route_suites.py bfcl_test --arm all --workers 6
python3 benchmarks/rust_route_suites.py injecagent_base --arm all --workers 6
python3 benchmarks/rust_route_suites.py injecagent_enh --arm all --workers 6
python3 benchmarks/bench_agentdojo_multiturn.py --tag r2_rust --workers 4

# MAUD pack-quality study (see benchmarks/maud/README.md; do not re-run test --again)
python3 benchmarks/maud/run.py baseline --jobs 8
python3 benchmarks/maud/run.py refine --jobs 8
python3 benchmarks/maud/run.py tune --jobs 8

# Regenerate all 7 blog charts directly from benchmarks/results/*.json
python3 benchmarks/generate_charts.py
```
