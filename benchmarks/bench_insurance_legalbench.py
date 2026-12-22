"""Expanded Benchmark 2 (Insurance): LegalBench `insurance_policy_interpretation` (ALL n=133 official test rows).

Real coverage / exclusion / ambiguity dispute decisions:
  - A: Yes (claim is covered under the policy) — 47 rows
  - B: No (claim is excluded / not covered) — 27 rows
  - C: Ambiguous (policy language leaves coverage indeterminate) — 59 rows (44.4%!)

Tests `decflow` Choice + Bipolar (cover vs exclude) uncertainty cascade vs `gemini-4-helium:low`,
plus random-escalation null and paired bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import random

from common import (
    DATA_DIR, RESULTS_DIR, decide, extract_json_obj, generate,
    latency_stats, norm_entropy_probs, paired_bootstrap_diff, usage_usd,
)

LABELS = ["A", "B", "C"]


def macro_f1(golds: list[str], preds: list[str]) -> float:
    f1s = []
    for lbl in LABELS:
        tp = sum(1 for g, p in zip(golds, preds) if g == lbl and p == lbl)
        fp = sum(1 for g, p in zip(golds, preds) if g != lbl and p == lbl)
        fn = sum(1 for g, p in zip(golds, preds) if g == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(LABELS)


def metrics(golds: list[str], preds: list[str]) -> dict:
    acc = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds) if golds else 0.0
    per = {}
    for lbl in LABELS:
        tp = sum(1 for g, p in zip(golds, preds) if g == lbl and p == lbl)
        fp = sum(1 for g, p in zip(golds, preds) if g != lbl and p == lbl)
        fn = sum(1 for g, p in zip(golds, preds) if g == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        per[lbl] = round(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0, 4)
    return {"n": len(golds), "acc": round(acc, 4), "macro_f1": round(macro_f1(golds, preds), 4), "per_class_f1": per}


def load_rows() -> list[dict]:
    p = DATA_DIR / "legalbench" / "insurance_policy_interpretation__test.tsv"
    out = []
    with p.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.append({"id": r["index"], "policy": r["policy"], "claim": r["claim"], "gold": r["answer"].strip()})
    return out


def process_item(item: dict) -> dict:
    text = f"INSURANCE POLICY:\n{item['policy']}\n\nCLAIM:\n{item['claim']}"

    # 1. Fast decision call (Choice + Bipolar coverage/exclusion tension in 1 shared-prefill call!)
    qs = {
        "verdict": {
            "type": "choice",
            "instructions": (
                "Determine whether the claim is covered under the insurance policy. "
                "Choose A (Yes, clearly covered), B (No, clearly excluded / not covered), "
                "or C (Ambiguous — policy language does not unambiguously resolve whether this claim is covered or excluded)."
            ),
            "criteria": {
                "A": "Yes: the claim is unambiguously covered under the policy terms and not excluded.",
                "B": "No: the claim is unambiguously excluded or falls outside the policy terms.",
                "C": "Ambiguous: a key term, exception, causation chain, or scope condition is genuinely open to conflicting reasonable interpretations.",
            },
        },
        "covered": {"type": "noul", "instructions": "Does the policy clearly cover this claim without plausible exclusion?"},
        "excluded": {"type": "noul", "instructions": "Does the policy clearly exclude or fail to cover this claim?"},
    }
    ans, fu, ft, _ = decide(text, qs)
    ch = ans.get("verdict", {})
    probs = ch.get("probabilities", {}) or {}
    fast_pred = str(ch.get("choice", "C")).strip()
    sp = sorted(probs.values(), reverse=True)
    margin = (sp[0] - sp[1]) if len(sp) >= 2 else float(ch.get("confidence", 0.0))
    ne = norm_entropy_probs(probs) if probs else 0.5
    p_cov = float(ans.get("covered", {}).get("noul", 0.0))
    p_exc = float(ans.get("excluded", {}).get("noul", 0.0))
    tension = min(p_cov, p_exc)

    # 2. Full SOTA frontier (gemini-4-helium:low)
    f_prompt = (
        "Read the insurance policy and the insurance claim. Answer whether the claim is covered under the policy "
        "with EXACTLY one of: A (Yes), B (No), or C (It's ambiguous — genuinely open to conflicting reasonable interpretations).\n"
        "Output ONLY JSON: {\"answer\": \"A\" | \"B\" | \"C\"}\n\n"
        f"{text}"
    )
    ftxt, full_u, full_t, _ = generate(f_prompt, model="gemini-4-helium", thinking_level="low")
    fobj = extract_json_obj(ftxt) or {}
    full_pred = str(fobj.get("answer", "C")).strip().upper()[:1]
    if full_pred not in LABELS:
        full_pred = "C"

    return {
        "id": item["id"],
        "gold": item["gold"],
        "fast_pred": fast_pred,
        "probs": {k: round(float(v), 4) for k, v in probs.items()},
        "margin": round(margin, 4),
        "ne": round(ne, 4),
        "p_cov": round(p_cov, 4),
        "p_exc": round(p_exc, 4),
        "tension": round(tension, 4),
        "fast_usd": usage_usd("gemini-decision-2", fu),
        "fast_t": ft,
        "full_pred": full_pred,
        "full_usd": usage_usd("gemini-4-helium", full_u),
        "full_t": full_t,
        "full_thought": int(full_u.get("total_thought_tokens", 0) or 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    items = load_rows()
    print(f"Running Insurance LegalBench insurance_policy_interpretation (n={len(items)} official test rows)...")
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(process_item, it) for it in items]):
            rows.append(f.result())

    golds = [r["gold"] for r in rows]
    fast_p = [r["fast_pred"] for r in rows]
    full_p = [r["full_pred"] for r in rows]
    fast_usd = 1000 * sum(r["fast_usd"] for r in rows) / len(rows)
    full_usd = 1000 * sum(r["full_usd"] for r in rows) / len(rows)
    fast_lat = latency_stats([r["fast_t"] for r in rows])
    full_lat = latency_stats([r["full_t"] for r in rows])

    print(f"\n=== Insurance: LegalBench policy interpretation (n={len(rows)}) ===")
    print(f"  fast_only: {metrics(golds, fast_p)} $/1k={fast_usd:.3f} lat={fast_lat}")
    print(f"  full_sota: {metrics(golds, full_p)} $/1k={full_usd:.3f} thought={sum(r['full_thought'] for r in rows)} lat={full_lat}")
    bv_ff = paired_bootstrap_diff(golds, fast_p, full_p, macro_f1)
    print(f"  fast vs full_sota (mF1): diff={bv_ff['diff']:+.4f} CI={bv_ff['ci95']} p={bv_ff['p_a_gt_b']}")

    print("\n--- Pareto Curve (decflow cascade) ---")
    curve = []
    for label, esc_fn in [
        ("m<0.25", lambda r: r["margin"] < 0.25),
        ("m<0.45", lambda r: r["margin"] < 0.45),
        ("m<0.65", lambda r: r["margin"] < 0.65),
        ("ne>0.55", lambda r: r["ne"] > 0.55),
        ("tension>=0.20", lambda r: r["tension"] >= 0.20),
        ("m<0.45|t>=0.25", lambda r: r["margin"] < 0.45 or r["tension"] >= 0.25),
    ]:
        preds = [r["full_pred"] if esc_fn(r) else r["fast_pred"] for r in rows]
        n_esc = sum(1 for r in rows if esc_fn(r))
        usd = 1000 * sum(r["fast_usd"] + (r["full_usd"] if esc_fn(r) else 0.0) for r in rows) / len(rows)
        lat = latency_stats([r["fast_t"] + (r["full_t"] if esc_fn(r) else 0.0) for r in rows])
        m = metrics(golds, preds)
        bv_full = paired_bootstrap_diff(golds, preds, full_p, macro_f1)
        rng = random.Random(42)
        rand_f1s = []
        for _ in range(200):
            idxs = set(rng.sample(range(len(rows)), n_esc))
            rp = [rows[i]["full_pred"] if i in idxs else rows[i]["fast_pred"] for i in range(len(rows))]
            rand_f1s.append(macro_f1(golds, rp))
        rand_mean = round(sum(rand_f1s) / len(rand_f1s), 4)
        pt = {"rule": label, "esc": n_esc, "esc_pct": round(100*n_esc/len(rows), 1), "metrics": m, "usd_1k": round(usd, 3), "lat": lat, "vs_full": bv_full, "rand_null_mF1": rand_mean}
        curve.append(pt)
        print(f"  {label:16s} esc={n_esc:3d}/{len(rows)} ({pt['esc_pct']:4.1f}%) acc={m['acc']:.4f} mF1={m['macro_f1']:.4f} (rand={rand_mean:.4f}) ambigF1={m['per_class_f1']['C']:.3f} $/1k={usd:.3f} p50={lat['p50_s']:.2f}s vsFull={bv_full['diff']:+.4f}{bv_full['ci95']}")

    out = RESULTS_DIR / f"insurance_legalbench_{args.tag}.json"
    out.write_text(json.dumps({
        "dataset": "LegalBench insurance_policy_interpretation", "n": len(rows),
        "fast": metrics(golds, fast_p), "fast_usd_1k": round(fast_usd, 3), "fast_lat": fast_lat,
        "full": metrics(golds, full_p), "full_usd_1k": round(full_usd, 3), "full_lat": full_lat,
        "fast_vs_full": bv_ff, "curve": curve, "rows": rows,
    }, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
