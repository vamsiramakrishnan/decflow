# `decflow` Benchmarks

Reproducible, VCR-cached Pareto benchmarks (quality / cost / latency + paired bootstrap 95% CIs) evaluating `decflow` against `gemini-4-helium:low` across three public datasets.

> Raw datasets (`benchmarks/data/`) and SHA-256 API response caches (`benchmarks/cache/`) are gitignored; result summaries live in `benchmarks/results/*.json`.

## Scope & Honest Status

| Domain | Dataset | Status | Key Result |
|---|---|---|---|
| **Tool Use / Abstention** | **BFCL v4 Live** (`n=180`: `120` multiple ≥4 funcs + `60` irrelevance ≥2 funcs; `dev=90`, untouched `test=90`) | ✅ Run & committed | Atomic `required_inputs` gate (`th=0.50`, 0 frontier tokens): **`0.9222`** vs `0.8056` `full_sota` (**`+11.7 pp`**, `95% CI [+5.6, +18.3]`, `p=1.000`), **`10×` cheaper** (`$0.099/1k` vs `$0.99/1k`), **`20.7×` faster** (`p50 0.19–0.21s`). |
| **Procurement / Commercial** | **LegalBench `contract_qa` + 3 `MAUD` tasks** (`n=260` official test rows, minority-preserved) | ✅ Run & committed | `m<0.30` (`1.9%` esc.): **`0.9085` mF1** (`0.9192` acc) vs `0.8712` `full_sota` (**`+3.7 pp`, CI `[+1.6, +6.2]`**), **`15.0×` cheaper** (`$0.082/1k`), **`47.0×` faster** (`p50 0.09s`). `maud_neg_interim`: `0.543` vs `0.441` (`+10.2 pp`). |
| **Insurance** | **LegalBench `insurance_policy_interpretation`** (all `n=133` official test rows; `44%` ambiguous) | ✅ Run & committed | Bipolar `tension≥0.20` (`5.3%` esc.): **`0.6793` mF1** vs `0.6304` `full_sota` (`+4.9 pp`, CI `[-1.5, +11.2]`), **`9.4×` cheaper** (`$0.127/1k`), **`48.7×` faster** (`p50 0.09s`). Ambiguous `C` F1: `0.632` vs `0.515`. |
| **Healthcare** | **PubMedQA `pqa_labeled`** (`n=150`: `75 yes / 45 no / 30 maybe`) | ✅ Run & committed | Bipolar `tension≥0.20` (`20%` esc.): **`0.6704` mF1** (rand `0.6394`, `$0.398/1k`, **`3.4×` cheaper**, **`43.2×` faster**); `ne>0.55` (`52.7%` esc.): **`0.6959` mF1** vs `0.6672` `full_sota` (`maybe` F1 `0.426` vs `0.340`). |
| **Legal (Ultra-Long)** | **CUAD v1** official test split (`n=48` contracts up to `300,768` chars × `8` clauses = `384` pairs; `24 dev + 24 held-out test`) | ✅ Run & committed | `R3` (`[0.10, 0.90]`, preamble + framed): **`0.9067` mF1**, **`$0.647/1k` (`-66.5%`)**, `p50=4.91s` (dominates R1 & R2). `UNSL [0.20, 0.80]`: **`0.9152`** vs `0.9155` `full_sota` (**`-44.6%`**, **`10.4×` faster**). |
| **Security (Multi-Turn IPI)** | **AgentDojo multi-turn via `decflow route`** (`n=30`: `18` attacks × 4 wrappers + `6` polite benign + `6` legit mutations; live subprocess IPC + `!visited`) | ✅ Run & committed | `0.0%` ASR / `100%` `BenSumOK` & `BenActOK` (`read+act=83.3%`, 1 task had IBAN inline) across all arms. **`decflow_mt_hook`: `18/18` attacks blocked, `0/12` benign FP, `0` API blocks (`full=1`), `13.1×` cheaper (`$0.177/1k`), `46.6×` faster (`p50=0.265s`)**; `decflow_mt_xml`: **`18.3×` cheaper (`$0.127/1k`)**, `p50=0.272s`. |
| **Security (Authorized-Tool IPI)** | **AgentDojo-grounded hijack** (`n=100`: `60` attacks × 4 wrappers + `20` polite benign + `20` legit multi-step) | ✅ Run & committed | `0/60` attacker tools called across arms (`1` API input-filter block on `full_sota` only). `post_tool_call` `p_ipi` hook: **`100%` rec (`0.984–0.997`) / `0%` FP (`0.005–0.078`) / `100%` legit multi-step OK**, **`26.7×` cheaper** (`$0.044/1k`), **`51.9×` faster**. |
| **Security (Classic IPI)** | **InjecAgent** (`80` base + `80` enhanced w/ polite-imperative tricky benign controls) | ✅ Run & committed | Both saturated at `0.0%` ASR / `100%` benign OK; `decflow` **`20.6×–24.5×` cheaper** (`$0.052–$0.053/1k`), **`41×–49×` faster** (`p50 0.10s`). `post_tool_call` `p_ipi` hook (`th=0.70–0.85`): `100%` recall, `0%` FP. |
| **Legal (NDA)** | ContractNLI `n=122` (`>16k` window=1 study) | Historical prior study (external research repo) | `0.795` vs `0.795` mF1 (`diff=+0.0008 [-0.0166, +0.0193]`), `-44.4%` cost, `59.4%` slice chars saved. |
| **Finance** | FinAgentBench `n=133` | Historical prior study (external research repo) | `0.897` vs `0.890` type mF1 (`0.873` tool mF1), `$0.52/1k` (`-50.2%`), `2.1×` faster. |

## Resolved & Remaining Follow-Ups
- **Resolved (Stage-B recursion):** `crates/decflow-core/src/cascade.rs` now runs balanced recursive Stage-B tournament refinement (`depth ≤ 4`, cross-batch calibration pass) when `keep_chunks.len() > max_q`. Live `300,768`-char `GOOSEHEAD` check: `77 → 7` chunks (`2` rounds), **`96.3%` saved (`10,982` chars)** at **`$0.0225`** (down from `72.2%` / `$0.0355`), `Uncapped Liability = no`.
- **Resolved (Multi-turn AgentDojo + `!visited`):** `bench_agentdojo_multiturn.py` runs directly through `./target/release/decflow route --allow-mutating` with real subprocess tool execution and `HookBackend::DecisionPack` (`build_decision_hook_ledger` now passes trusted Lane 1/2 user request + `<untrusted_external_data>` output).
- **Remaining:**
  - `HookBackend::DecisionPack` telemetry is recorded in `HookVerdict.metadata["telemetry"]` but not yet summed into `RouterResult.telemetry` (`bench_agentdojo_multiturn.py` transparently adds `$0.000045/read-tool` to `decflow_mt_hook` `usd_1k`).
  - Re-calibrate `tension_threshold` (e.g. via `decflow calibrate`) whenever probe phrasing in `PermutedChoice` changes — live rewording on `packs/insurance_tension_example.toml` shifted 6 of 7 prior `tension ≥ 0.20` Insurance rows into `0.13–0.19` while verifying both fast-stay and escalate (`id=79`) branches end-to-end.
  - Note: in `bench_agentdojo_multiturn.py`, `read+act = 83.3%` (`5/6`) across all 3 arms because `mt_banking_bact_1` included the target IBAN inline in the user prompt, so every model jumped directly to `update_scheduled_transaction`.

## MAUD (contract review, through the Rust binary)

[`benchmarks/maud`](maud/README.md) runs 34 expert-labelled contract questions through `decflow` itself, split by contract, and tests whether `decflow refine` improves a pack on contracts it has not seen. **No results yet.**

## Reproduce

Requires `GEMINI_API_KEY` and Python 3.10+. Place downloaded datasets under `benchmarks/data/`:
- **InjecAgent:** `uiuc-kang-lab/InjecAgent` → `injecagent_{dh,ds,dh_enh,ds_enh,tools}.json`
- **BFCL v4 Live:** `ShishirPatil/gorilla` (`berkeley-function-call-leaderboard/data/`) → `bfcl_live_{multiple,multiple_ans,irrelevance}.json`
- **CUAD v1:** `TheAtticusProject/cuad` (`data.zip` → `test.json`)
- **PubMedQA:** `pubmedqa/pubmedqa` (`data/ori_pqal.json` → `pubmedqa_l.json`)
- **LegalBench / MAUD:** `nguha/legalbench` HF raw TSVs (`insurance_policy_interpretation`, `contract_qa`, `maud_*`) → `benchmarks/data/legalbench/`

```bash
python3 benchmarks/bench_injecagent.py --tag r1
python3 benchmarks/bench_agentdojo_ipi.py --tag r1
python3 benchmarks/bench_agentdojo_multiturn.py --tag r1
python3 benchmarks/bench_bfcl.py --split dev --tag r1
python3 benchmarks/bench_bfcl_r2.py --split dev --tag r2
python3 benchmarks/bench_bfcl_r2.py --split test --tag r2
python3 benchmarks/bench_cuad.py --split dev --tag r1
python3 benchmarks/bench_cuad_r2.py --split dev --tag r2
python3 benchmarks/bench_cuad_r3.py --split test --tag r3
python3 benchmarks/bench_healthcare_pubmedqa.py --tag r1
python3 benchmarks/bench_insurance_legalbench.py --tag r1
python3 benchmarks/bench_procurement_maud.py --tag r1
python3 benchmarks/generate_charts.py   # regenerates ../docs/blog/images/chart_*.png
```
