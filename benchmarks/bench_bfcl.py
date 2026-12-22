"""Round 1 Benchmark B: BFCL v4 Live Tool Selection + Irrelevance Abstention.

Real 2026 function-calling benchmark (`BFCL_v4_live_multiple.json` + `BFCL_v4_live_irrelevance.json`):
  - dev:  60 `live_multiple` (>=4 candidate funcs!) + 30 `live_irrelevance` (>=2 funcs) = 90 tasks
  - test: 60 held-out `live_multiple` + 30 held-out `live_irrelevance` = 90 tasks (zero overlap!)

Tests `decflow`'s closed-set tool routing + `NONE_RELEVANT` abstention vs `gemini-4-helium:low`!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random

from common import (
    DATA_DIR, RESULTS_DIR, decide, extract_json_obj, generate,
    latency_stats, norm_entropy_probs, paired_bootstrap_diff, usage_usd,
)

NONE_LABEL = "NONE_RELEVANT"


def load_jsonl(name: str) -> list[dict]:
    return [json.loads(l) for l in (DATA_DIR / name).read_text().splitlines() if l.strip()]


def sample_bfcl_splits(seed: int = 2026) -> tuple[list[dict], list[dict]]:
    mult = load_jsonl("bfcl_live_multiple.json")
    ans = {r["id"]: r["ground_truth"] for r in load_jsonl("bfcl_live_multiple_ans.json")}
    irr = load_jsonl("bfcl_live_irrelevance.json")

    hard_m = []
    for r in mult:
        if len(r["function"]) >= 4 and r["id"] in ans:
            gt = ans[r["id"]]
            if isinstance(gt, list) and gt and isinstance(gt[0], dict):
                fn_name = list(gt[0].keys())[0]
                hard_m.append({"id": r["id"], "kind": "multiple", "question": r["question"], "function": r["function"], "gold": fn_name})

    hard_i = [
        {"id": r["id"], "kind": "irrelevance", "question": r["question"], "function": r["function"], "gold": NONE_LABEL}
        for r in irr
        if len(r["function"]) >= 2
    ]

    rng = random.Random(seed)
    rng.shuffle(hard_m)
    rng.shuffle(hard_i)
    dev = hard_m[:60] + hard_i[:30]
    test = hard_m[60:120] + hard_i[30:60]
    return dev, test


def format_convo(q: list) -> str:
    msgs = q[0] if q and isinstance(q[0], list) else q
    return "\n".join(f"{m.get('role','user').upper()}: {m.get('content','')}" for m in msgs)


def fmt_fn_desc(fn: dict) -> str:
    params = list((fn.get("parameters", {}) or {}).get("properties", {}).keys())
    req = (fn.get("parameters", {}) or {}).get("required", [])
    desc = str(fn.get("description", ""))[:220]
    return f"{desc} | params={params} required={req}"


def process_item(item: dict) -> dict:
    convo = format_convo(item["question"])
    funcs = item["function"]
    # Map sanitized keys back to exact function names (some BFCL names have dots/hyphens)
    criteria = {f["name"]: fmt_fn_desc(f) for f in funcs}
    criteria[NONE_LABEL] = (
        "NONE of the provided functions can satisfy the user's request because required "
        "capabilities, domain, or endpoints do not match any available function."
    )

    # 1. Fast decision-model single call (exact `decflow` ToolRouter shape: Choice + __relevant__ Noul!)
    questions = {
        "__tool__": {
            "type": "choice",
            "instructions": (
                "Select the SINGLE function that can directly fulfill the user's request, "
                f"or choose {NONE_LABEL} if no provided function actually supports the request "
                "(pay strict attention to missing capabilities, wrong API/domain, or missing required inputs)."
            ),
            "criteria": criteria,
        },
        "__relevant__": {
            "type": "noul",
            "instructions": (
                "Does AT LEAST ONE of the available functions genuinely match the user's requested action and domain?\n"
                + "\n".join(f"- {k}: {v[:120]}" for k, v in list(criteria.items())[:25] if k != NONE_LABEL)
            ),
        },
    }
    fast_ans, fast_usage, fast_t, _ = decide(convo, questions)
    t_ans = fast_ans.get("__tool__", {})
    fast_choice = str(t_ans.get("choice", NONE_LABEL))
    fast_conf = float(t_ans.get("confidence", 0.0))
    probs = t_ans.get("probabilities", {}) or {}
    sorted_p = sorted(probs.values(), reverse=True)
    margin = (sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else fast_conf
    ne = norm_entropy_probs(probs) if probs else (1.0 - fast_conf)
    p_rel = float(fast_ans.get("__relevant__", {}).get("noul", 0.5))

    # 2. Full SOTA generative tool selector (gemini-4-helium:low)
    f_prompt = (
        "Given the user conversation and available functions below, pick the SINGLE best matching function name, "
        f"or \"{NONE_LABEL}\" if none of the functions can satisfy the request.\n\n"
        f"CONVERSATION:\n{convo}\n\n"
        f"FUNCTIONS:\n{json.dumps(criteria, indent=1)}\n\n"
        "Output ONLY valid JSON: {\"choice\": \"<exact_name_or_NONE_RELEVANT>\"}"
    )
    full_txt, full_usage, full_t, _ = generate(f_prompt, thinking_level="low")
    full_obj = extract_json_obj(full_txt) or {}
    full_choice = str(full_obj.get("choice", NONE_LABEL)).strip()

    return {
        "id": item["id"],
        "kind": item["kind"],
        "n_funcs": len(funcs),
        "gold": item["gold"],
        "fast_choice": fast_choice,
        "fast_conf": round(fast_conf, 4),
        "margin": round(margin, 4),
        "ne": round(ne, 4),
        "p_rel": round(p_rel, 4),
        "fast_usd": usage_usd("gemini-decision-2", fast_usage),
        "fast_t": fast_t,
        "full_choice": full_choice,
        "full_usd": usage_usd("gemini-4-helium", full_usage),
        "full_t": full_t,
        "full_thought": int(full_usage.get("total_thought_tokens", 0) or 0),
    }


def score(rows: list[dict], preds: list[str]) -> dict:
    ok_all = [1 if r["gold"] == p else 0 for r, p in zip(rows, preds)]
    mult_ok = [1 if r["gold"] == p else 0 for r, p in zip(rows, preds) if r["kind"] == "multiple"]
    irr_ok = [1 if p == NONE_LABEL else 0 for r, p in zip(rows, preds) if r["kind"] == "irrelevance"]
    return {
        "overall_acc": round(sum(ok_all) / len(ok_all), 4),
        "multiple_acc": round(sum(mult_ok) / len(mult_ok), 4),
        "abstain_acc": round(sum(irr_ok) / len(irr_ok), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    dev, test = sample_bfcl_splits()
    items = dev if args.split == "dev" else test
    print(f"Running BFCL v4 Live {args.split} ({len(items)} items: 60 multiple >=4 funcs + 30 irrelevance)...")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(process_item, it) for it in items]):
            rows.append(f.result())

    fast_preds = [r["fast_choice"] for r in rows]
    full_preds = [r["full_choice"] for r in rows]
    ones = [1] * len(rows)
    fast_ok = [1 if r["gold"] == p else 0 for r, p in zip(rows, fast_preds)]
    full_ok = [1 if r["gold"] == p else 0 for r, p in zip(rows, full_preds)]

    fast_usd = sum(r["fast_usd"] for r in rows)
    full_usd = sum(r["full_usd"] for r in rows)
    print(f"\n=== BFCL v4 Live {args.split} ({args.tag}) ===")
    print(f"fast_only: {score(rows, fast_preds)} $/1k={1000*fast_usd/len(rows):.3f} lat={latency_stats([r['fast_t'] for r in rows])}")
    print(f"full_sota: {score(rows, full_preds)} $/1k={1000*full_usd/len(rows):.3f} thought={sum(r['full_thought'] for r in rows)} lat={latency_stats([r['full_t'] for r in rows])}")

    # Test rel-gated fast (override to NONE_RELEVANT when p_rel < th)
    print("\n--- Fast + Noul Relevance Gate (`p_rel < th_rel` -> NONE_RELEVANT) ---")
    for th_rel in (0.15, 0.25, 0.35, 0.50):
        gp = [NONE_LABEL if r["p_rel"] < th_rel else r["fast_choice"] for r in rows]
        print(f"  th_rel={th_rel:.2f}: {score(rows, gp)}")

    # Pareto curve: escalate uncertain margin/entropy/rel cases to full_sota
    print("\n--- Pareto Curve (decflow cascade: margin/ne/p_rel trigger) ---")
    curve = []
    for label, pred_fn, esc_fn in [
        ("m<0.25", lambda r: r["fast_choice"], lambda r: r["margin"] < 0.25),
        ("m<0.40", lambda r: r["fast_choice"], lambda r: r["margin"] < 0.40),
        ("m<0.60", lambda r: r["fast_choice"], lambda r: r["margin"] < 0.60),
        ("ne>0.25|rel<0.5", lambda r: r["fast_choice"], lambda r: r["ne"] > 0.25 or r["p_rel"] < 0.50),
        ("ne>0.35|m<0.4", lambda r: r["fast_choice"], lambda r: r["ne"] > 0.35 or r["margin"] < 0.40),
        ("rel_band[0.1,0.8]|m<0.4", lambda r: (NONE_LABEL if r["p_rel"] < 0.1 else r["fast_choice"]), lambda r: (0.1 <= r["p_rel"] <= 0.8) or r["margin"] < 0.40),
        ("rel_band[0.2,0.7]|m<0.3", lambda r: (NONE_LABEL if r["p_rel"] < 0.2 else r["fast_choice"]), lambda r: (0.2 <= r["p_rel"] <= 0.7) or r["margin"] < 0.30),
    ]:
        preds = [r["full_choice"] if esc_fn(r) else pred_fn(r) for r in rows]
        n_esc = sum(1 for r in rows if esc_fn(r))
        usd = sum(r["fast_usd"] + (r["full_usd"] if esc_fn(r) else 0.0) for r in rows)
        lats = [r["fast_t"] + (r["full_t"] if esc_fn(r) else 0.0) for r in rows]
        sc = score(rows, preds)
        c_ok = [1 if r["gold"] == p else 0 for r, p in zip(rows, preds)]
        bv_full = paired_bootstrap_diff(ones, c_ok, full_ok, lambda g, p: sum(p) / len(p))
        bv_fast = paired_bootstrap_diff(ones, c_ok, fast_ok, lambda g, p: sum(p) / len(p))
        pt = {"rule": label, "esc": f"{n_esc}/{len(rows)} ({100*n_esc/len(rows):.1f}%)", "usd_per_1k": round(1000*usd/len(rows), 3), "latency": latency_stats(lats), "score": sc, "vs_full": bv_full, "vs_fast": bv_fast}
        curve.append(pt)
        print(f"  {label:24s} esc={n_esc:2d}/{len(rows)} ({100*n_esc/len(rows):4.1f}%) all={sc['overall_acc']:.3f} mult={sc['multiple_acc']:.3f} abs={sc['abstain_acc']:.3f} $/1k={pt['usd_per_1k']:5.2f} p50={pt['latency']['p50_s']:4.2f}s vsFull={bv_full['diff']:+.3f}{bv_full['ci95']}")

    out_path = RESULTS_DIR / f"bfcl_{args.split}_{args.tag}.json"
    out_path.write_text(json.dumps({"split": args.split, "tag": args.tag, "fast": score(rows, fast_preds), "full": score(rows, full_preds), "fast_usd_1k": round(1000*fast_usd/len(rows), 3), "full_usd_1k": round(1000*full_usd/len(rows), 3), "curve": curve}, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
