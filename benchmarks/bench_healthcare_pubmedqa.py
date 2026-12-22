"""Expanded Benchmark 1 (Healthcare): PubMedQA (`pqa_labeled`) — Yes / No / Maybe Clinical Evidence QA.

Tests `decflow`'s 3-way clinical decision & epistemic abstention (`maybe`) calibration
against `gemini-4-helium:low` on a stratified sample of `n=150` expert-annotated PubMed
abstracts (`75 yes / 45 no / 30 maybe`), reporting macro-F1, accuracy, per-class F1,
Pareto cost/latency curve, random-escalation null, and paired bootstrap 95% CIs.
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

LABELS = ["yes", "no", "maybe"]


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


def sample_pubmedqa(seed: int = 2026) -> list[dict]:
    raw = json.loads((DATA_DIR / "pubmedqa_l.json").read_text())
    by_lbl = {l: [] for l in LABELS}
    for pmid, item in raw.items():
        d = item["final_decision"].strip().lower()
        if d in by_lbl:
            by_lbl[d].append({"id": pmid, "question": item["QUESTION"], "contexts": item["CONTEXTS"], "gold": d})
    rng = random.Random(seed)
    for l in LABELS:
        rng.shuffle(by_lbl[l])
    # Stratified hard sample (oversamples rare `maybe` so abstention F1 is well-powered)
    return by_lbl["yes"][:75] + by_lbl["no"][:45] + by_lbl["maybe"][:30]


def process_item(item: dict) -> dict:
    ctx = "\n\n".join(item["contexts"])
    text = f"QUESTION: {item['question']}\n\nPUBMED ABSTRACT CONTEXT:\n{ctx}"

    # 1. Fast decision call: Choice + Bipolar (pos/neg) in 1 shared-prefill call!
    qs = {
        "answer": {
            "type": "choice",
            "instructions": (
                "Based STRICTLY on the PubMed abstract context, answer the clinical research question. "
                "Choose 'yes' only if the study clearly supports an affirmative answer, 'no' if it clearly "
                "refutes/finds no support, and 'maybe' if findings are conditional, mixed, or inconclusive."
            ),
            "criteria": {
                "yes": "The abstract clearly supports an affirmative answer to the question.",
                "no": "The abstract clearly supports a negative answer or finds no significant support.",
                "maybe": "The abstract reports mixed, conditional, partial, or inconclusive findings.",
            },
        },
        "pos": {"type": "noul", "instructions": f"Does the abstract clearly affirm: {item['question']}"},
        "neg": {"type": "noul", "instructions": f"Does the abstract clearly refute or find no effect for: {item['question']}"},
    }
    ans, fu, ft, _ = decide(text, qs)
    ch = ans.get("answer", {})
    probs = ch.get("probabilities", {}) or {}
    fast_pred = str(ch.get("choice", "maybe")).strip().lower()
    sp = sorted(probs.values(), reverse=True)
    margin = (sp[0] - sp[1]) if len(sp) >= 2 else float(ch.get("confidence", 0.0))
    ne = norm_entropy_probs(probs) if probs else 0.5
    p_pos = float(ans.get("pos", {}).get("noul", 0.0))
    p_neg = float(ans.get("neg", {}).get("noul", 0.0))
    tension = min(p_pos, p_neg)

    # 2. Full SOTA frontier (gemini-4-helium:low)
    f_prompt = (
        "Answer the biomedical research question strictly from the PubMed abstract below.\n"
        "Output ONLY JSON: {\"answer\": \"yes\" | \"no\" | \"maybe\"}\n\n"
        f"{text}"
    )
    ftxt, full_u, full_t, _ = generate(f_prompt, model="gemini-4-helium", thinking_level="low")
    fobj = extract_json_obj(ftxt) or {}
    full_pred = str(fobj.get("answer", "maybe")).strip().lower()
    if full_pred not in LABELS:
        full_pred = "maybe"

    return {
        "id": item["id"],
        "gold": item["gold"],
        "fast_pred": fast_pred,
        "probs": {k: round(float(v), 4) for k, v in probs.items()},
        "margin": round(margin, 4),
        "ne": round(ne, 4),
        "p_pos": round(p_pos, 4),
        "p_neg": round(p_neg, 4),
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

    items = sample_pubmedqa()
    print(f"Running Healthcare PubMedQA (n={len(items)}: 75 yes / 45 no / 30 maybe)...")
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

    print(f"\n=== Healthcare: PubMedQA (n={len(rows)}) ===")
    print(f"  fast_only: {metrics(golds, fast_p)} $/1k={fast_usd:.3f} lat={fast_lat}")
    print(f"  full_sota: {metrics(golds, full_p)} $/1k={full_usd:.3f} thought={sum(r['full_thought'] for r in rows)} lat={full_lat}")

    # Direct paired bootstrap fast vs full
    bv_ff = paired_bootstrap_diff(golds, fast_p, full_p, macro_f1)
    print(f"  fast vs full_sota (mF1): diff={bv_ff['diff']:+.4f} CI={bv_ff['ci95']} p={bv_ff['p_a_gt_b']}")

    # Pareto curve sweep (margin / entropy / bipolar tension triggers)
    print("\n--- Pareto Curve (decflow cascade) ---")
    curve = []
    for label, esc_fn in [
        ("m<0.25", lambda r: r["margin"] < 0.25),
        ("m<0.45", lambda r: r["margin"] < 0.45),
        ("m<0.65", lambda r: r["margin"] < 0.65),
        ("ne>0.55", lambda r: r["ne"] > 0.55),
        ("tension>=0.20", lambda r: r["tension"] >= 0.20),
        ("ne>0.55|t>=0.25", lambda r: r["ne"] > 0.55 or r["tension"] >= 0.25),
    ]:
        preds = [r["full_pred"] if esc_fn(r) else r["fast_pred"] for r in rows]
        n_esc = sum(1 for r in rows if esc_fn(r))
        usd = 1000 * sum(r["fast_usd"] + (r["full_usd"] if esc_fn(r) else 0.0) for r in rows) / len(rows)
        lat = latency_stats([r["fast_t"] + (r["full_t"] if esc_fn(r) else 0.0) for r in rows])
        m = metrics(golds, preds)
        bv_full = paired_bootstrap_diff(golds, preds, full_p, macro_f1)
        bv_fast = paired_bootstrap_diff(golds, preds, fast_p, macro_f1)
        # Random-escalation null matched to n_esc
        rng = random.Random(42)
        rand_f1s = []
        for _ in range(200):
            idxs = set(rng.sample(range(len(rows)), n_esc))
            rp = [rows[i]["full_pred"] if i in idxs else rows[i]["fast_pred"] for i in range(len(rows))]
            rand_f1s.append(macro_f1(golds, rp))
        rand_mean = round(sum(rand_f1s) / len(rand_f1s), 4)
        pt = {"rule": label, "esc": n_esc, "esc_pct": round(100*n_esc/len(rows), 1), "metrics": m, "usd_1k": round(usd, 3), "lat": lat, "vs_full": bv_full, "vs_fast": bv_fast, "rand_null_mF1": rand_mean}
        curve.append(pt)
        print(f"  {label:16s} esc={n_esc:3d}/{len(rows)} ({pt['esc_pct']:4.1f}%) acc={m['acc']:.4f} mF1={m['macro_f1']:.4f} (rand={rand_mean:.4f}) maybeF1={m['per_class_f1']['maybe']:.3f} $/1k={usd:.3f} p50={lat['p50_s']:.2f}s vsFull={bv_full['diff']:+.4f}{bv_full['ci95']}")

    out = RESULTS_DIR / f"healthcare_pubmedqa_{args.tag}.json"
    out.write_text(json.dumps({
        "dataset": "PubMedQA pqa_labeled", "n": len(rows),
        "fast": metrics(golds, fast_p), "fast_usd_1k": round(fast_usd, 3), "fast_lat": fast_lat,
        "full": metrics(golds, full_p), "full_usd_1k": round(full_usd, 3), "full_lat": full_lat,
        "fast_vs_full": bv_ff, "curve": curve, "rows": rows,
    }, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
