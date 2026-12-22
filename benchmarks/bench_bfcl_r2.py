"""Round 2 Benchmark B: BFCL v4 Live — 2-Stage Precondition Verification Gate.

Tests `decflow`'s Round 2 durable architecture upgrade (`ToolRouter` Stage-2
`verify_tool_preconditions`: separate Intent Match from Required-Input / Exact-Fit
Precondition Satisfaction) against Round 1 `fast_only` and `full_sota` (`gemini-4-helium:low`).

Supports `--split dev` (calibration) and `--split test` (untouched held-out verification!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

import bench_bfcl as bb
from common import (
    RESULTS_DIR, decide, extract_json_obj, generate,
    latency_stats, paired_bootstrap_diff, usage_usd,
)

NONE_LABEL = bb.NONE_LABEL


def eval_stage2(item: dict) -> dict:
    # Stage 1 (exact Round 1 cached call — $0.00 on dev!)
    r1 = bb.process_item(item)
    chosen = r1["fast_choice"]
    if chosen == NONE_LABEL:
        return {
            **r1,
            "s2_ran": False,
            "min_req_p": 1.0,
            "exact_fit_p": 1.0,
            "missing_at_50": [],
            "s2_usd": 0.0,
            "s2_t": 0.0,
        }

    fn = next((f for f in item["function"] if f["name"] == chosen), None)
    if fn is None:
        return {
            **r1,
            "s2_ran": False,
            "min_req_p": 0.0,
            "exact_fit_p": 0.0,
            "missing_at_50": ["unknown_tool"],
            "s2_usd": 0.0,
            "s2_t": 0.0,
        }

    params_obj = fn.get("parameters", {}) or {}
    props = params_obj.get("properties", {}) or {}
    req_names = list(params_obj.get("required", []) or [])
    fn_desc = str(fn.get("description", ""))

    # Mirror `crates/decflow-core/src/router.rs::verify_tool_preconditions` verbatim!
    questions: dict = {}
    for rn in req_names:
        pinfo = props.get(rn, {}) or {}
        pty = pinfo.get("type", "")
        pdesc = str(pinfo.get("description", ""))[:220]
        p_enum = pinfo.get("enum")
        enum_hint = f" allowed={p_enum}" if p_enum else ""
        # Sanitize key for /v1beta/decisions (same as `gemini.rs::sanitize_question_id`)
        qk = f"req__{''.join(c if c.isalnum() or c in '_-' else '_' for c in rn)[:48]}"
        questions[qk] = {
            "type": "noul",
            "instructions": (
                f"For tool `{chosen}` ({fn_desc[:180]}), is the REQUIRED parameter `{rn}` "
                f"(({pty}) {pdesc}{enum_hint}) EXPLICITLY supplied with concrete value(s) in "
                "the conversation — without guessing, inventing, or assuming defaults?"
            ),
        }

    questions["exact_fit"] = {
        "type": "noul",
        "instructions": (
            f"Does a SINGLE call to `{chosen}` ({fn_desc[:180]}) strictly satisfy the user's "
            "request domain, action, and cardinality (for example, NOT requesting multiple "
            "entities when this tool accepts only one, and NOT requiring an unsupported filter/action)?"
        ),
    }

    convo = bb.format_convo(item["question"])
    s2_input = f"LANE 1 - IMMUTABLE EVIDENCE LEDGER:\n[conversation]\n{convo}\n\nCANDIDATE_TOOL: {chosen}"
    ans, usage, dt, _ = decide(s2_input, questions)

    req_ps = {}
    for rn in req_names:
        qk = f"req__{''.join(c if c.isalnum() or c in '_-' else '_' for c in rn)[:48]}"
        req_ps[rn] = float(ans.get(qk, {}).get("noul", 0.0))
    min_req_p = min(req_ps.values()) if req_ps else 1.0
    exact_fit_p = float(ans.get("exact_fit", {}).get("noul", 1.0))

    return {
        **r1,
        "s2_ran": True,
        "req_ps": {k: round(v, 4) for k, v in req_ps.items()},
        "min_req_p": round(min_req_p, 4),
        "exact_fit_p": round(exact_fit_p, 4),
        "missing_at_50": [k for k, v in req_ps.items() if v < 0.50] + (["exact_fit"] if exact_fit_p < 0.50 else []),
        "s2_usd": usage_usd("gemini-decision-2", usage),
        "s2_t": dt,
    }


def predict_2stage(row: dict, th_req: float, th_fit: float) -> str:
    if row["fast_choice"] == NONE_LABEL:
        return NONE_LABEL
    if not row["s2_ran"]:
        return row["fast_choice"]
    if row["min_req_p"] < th_req or row["exact_fit_p"] < th_fit:
        return NONE_LABEL
    return row["fast_choice"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    dev, test = bb.sample_bfcl_splits()
    items = dev if args.split == "dev" else test
    print(f"Running BFCL v4 Live {args.split} ({args.tag}) — 2-Stage Precondition Gate ({len(items)} items)...")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(eval_stage2, it) for it in items]):
            rows.append(f.result())

    ones = [1] * len(rows)
    r1_preds = [r["fast_choice"] for r in rows]
    full_preds = [r["full_choice"] for r in rows]
    r1_ok = [1 if r["gold"] == p else 0 for r, p in zip(rows, r1_preds)]
    full_ok = [1 if r["gold"] == p else 0 for r, p in zip(rows, full_preds)]

    tot_r1_usd = sum(r["fast_usd"] for r in rows)
    tot_r2_usd = sum(r["fast_usd"] + r["s2_usd"] for r in rows)
    tot_full_usd = sum(r["full_usd"] for r in rows)
    r2_lats = [r["fast_t"] + r["s2_t"] for r in rows]

    print(f"\n=== BFCL v4 Live {args.split} ({args.tag}) Comparison ===")
    print(f"full_sota (helium:l):  {bb.score(rows, full_preds)} $/1k={1000*tot_full_usd/len(rows):.3f} lat={latency_stats([r['full_t'] for r in rows])}")
    print(f"r1_fast_only (1-stg):  {bb.score(rows, r1_preds)} $/1k={1000*tot_r1_usd/len(rows):.3f} lat={latency_stats([r['fast_t'] for r in rows])}")

    print("\n--- Round 2: 2-Stage Precondition Gate (`Select -> Verify Preconditions`, 0 frontier tokens!) ---")
    best = None
    sweep = []
    for th_req, th_fit in [(0.35, 0.35), (0.50, 0.50), (0.50, 0.35), (0.60, 0.50), (0.65, 0.50), (0.70, 0.50)]:
        p2 = [predict_2stage(r, th_req, th_fit) for r in rows]
        sc = bb.score(rows, p2)
        ok2 = [1 if r["gold"] == p else 0 for r, p in zip(rows, p2)]
        bv_full = paired_bootstrap_diff(ones, ok2, full_ok, lambda g, p: sum(p) / len(p))
        bv_r1 = paired_bootstrap_diff(ones, ok2, r1_ok, lambda g, p: sum(p) / len(p))
        entry = {
            "th_req": th_req, "th_fit": th_fit, "score": sc,
            "usd_per_1k": round(1000 * tot_r2_usd / len(rows), 3),
            "latency": latency_stats(r2_lats),
            "vs_full": bv_full, "vs_r1": bv_r1,
        }
        sweep.append(entry)
        mark = "  <-- DEFAULT (0.50/0.50)" if (th_req, th_fit) == (0.50, 0.50) else ""
        print(f"  th=({th_req:.2f},{th_fit:.2f}): all={sc['overall_acc']:.4f} mult={sc['multiple_acc']:.4f} abs={sc['abstain_acc']:.4f} $/1k={entry['usd_per_1k']:.3f} p50={entry['latency']['p50_s']:.3f}s vsFull={bv_full['diff']:+.4f}{bv_full['ci95']} vsR1={bv_r1['diff']:+.4f}{bv_r1['ci95']}{mark}")
        if best is None or sc["overall_acc"] > best["score"]["overall_acc"]:
            best = entry

    out = RESULTS_DIR / f"bfcl_{args.split}_{args.tag}.json"
    out.write_text(json.dumps({
        "split": args.split,
        "tag": args.tag,
        "n": len(rows),
        "full": bb.score(rows, full_preds),
        "full_usd_1k": round(1000 * tot_full_usd / len(rows), 3),
        "full_lat": latency_stats([r["full_t"] for r in rows]),
        "r1": bb.score(rows, r1_preds),
        "r1_usd_1k": round(1000 * tot_r1_usd / len(rows), 3),
        "r1_lat": latency_stats([r["fast_t"] for r in rows]),
        "r2_sweep": sweep,
        "rows": rows,
    }, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
