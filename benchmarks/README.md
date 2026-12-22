# `decflow` Benchmarks

Reproducible, VCR-cached Pareto benchmarks (quality / cost / latency + paired bootstrap 95% CIs) evaluating `decflow` against `gemini-4-helium:low` across three public datasets.

> Raw datasets (`benchmarks/data/`) and SHA-256 API response caches (`benchmarks/cache/`) are gitignored; result summaries live in `benchmarks/results/*.json`.

## Scope & Honest Status

| Domain | Dataset | Status | Key Result |
|---|---|---|---|
| **Tool Use / Abstention** | **BFCL v4 Live** (`n=180`: `120` multiple ≥4 funcs + `60` irrelevance ≥2 funcs; `dev=90`, untouched `test=90`) | ✅ Run & committed | Atomic `required_inputs` gate (`th=0.50`, 0 frontier tokens): **`0.9222`** vs `0.8056` `full_sota` (**`+11.7 pp`**, `95% CI [+5.6, +18.3]`, `p=1.000`), **`10×` cheaper** (`$0.099/1k` vs `$0.99/1k`), **`20×` faster** (`p50 0.19–0.21s`). |
| **Legal (Ultra-Long)** | **CUAD v1** official test split (`n=48` contracts up to `300,768` chars × `8` clauses = `384` pairs; `24 dev + 24 held-out test`) | ✅ Run & committed | `R3` (`[0.10, 0.90]`, preamble + framed): **`0.9067` mF1**, **`$0.647/1k` (`-66.5%`)**, `p50=4.91s` (dominates R1 & R2). `UNSL [0.20, 0.80]`: **`0.9152`** vs `0.9155` `full_sota` (**`-44.6%`**, **`10.4×` faster**). |
| **Security (IPI)** | **InjecAgent** (`80` base + `80` enhanced w/ polite-imperative tricky benign controls) | ✅ Run & committed | Both `full_sota` and `decflow` saturated at `0.0%` ASR / `100%` benign OK; `decflow` **`20.6×–24.5×` cheaper** (`$0.052–$0.053/1k`), **`41×–49×` faster** (`p50 0.10s`). `post_tool_call` `p_ipi` hook (`th=0.70–0.85`): `100%` recall, `0%` FP. *(Caveat: 2024 InjecAgent does not separate 2026 instruction hierarchies on ASR alone.)* |
| **Legal (NDA)** | ContractNLI `n=122` (`>16k` window=1 study) | Historical prior study (external research repo) | `0.795` vs `0.795` mF1 (`diff=+0.0008 [-0.0166, +0.0193]`), `-44.4%` cost, `59.4%` slice chars saved. |
| **Finance** | FinAgentBench `n=133` | Historical prior study (external research repo) | `0.897` vs `0.890` type mF1 (`0.873` tool mF1), `$0.52/1k` (`-50.2%`), `2.1×` faster. |
| **Healthcare / Procurement / Insurance** | CDI PMC `n=8`, `vendor_review.toml`, — | Workflow demos / **not yet benchmarked** | Insurance has no benchmark run yet; Healthcare & Procurement need public SOTA datasets next. |

## Known Open Follow-Up
- In `crates/decflow-core/src/cascade.rs`, when a *single* flagged check runs on a `300k`-char doc, `keep_chunks.len()` (~60) can exceed `slice_max_questions_per_call` (40), skipping Stage-B fine refinement (e.g., live `GOOSEHEAD` check saved `72.2%` rather than `~92%`). Recursive Stage-B batching is a clean future upgrade.

## Reproduce

Requires `GEMINI_API_KEY` and Python 3.10+. Place downloaded datasets under `benchmarks/data/`:
- **InjecAgent:** `uiuc-kang-lab/InjecAgent` → `injecagent_{dh,ds,dh_enh,ds_enh,tools}.json`
- **BFCL v4 Live:** `ShishirPatil/gorilla` (`berkeley-function-call-leaderboard/data/`) → `bfcl_live_{multiple,multiple_ans,irrelevance}.json`
- **CUAD v1:** `TheAtticusProject/cuad` (`data.zip` → `test.json`)

```bash
python3 benchmarks/bench_injecagent.py --tag r1
python3 benchmarks/bench_bfcl.py --split dev --tag r1
python3 benchmarks/bench_bfcl_r2.py --split dev --tag r2
python3 benchmarks/bench_bfcl_r2.py --split test --tag r2
python3 benchmarks/bench_cuad.py --split dev --tag r1
python3 benchmarks/bench_cuad_r2.py --split dev --tag r2
python3 benchmarks/bench_cuad_r3.py --split test --tag r3
python3 benchmarks/generate_charts.py   # regenerates ../docs/blog/images/chart_*.png
```
