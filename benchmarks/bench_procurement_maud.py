"""Expanded Benchmark 3 (Procurement / Commercial Deal Terms): LegalBench `contract_qa` + 3 MAUD Tasks.

Tests nested multi-carve-out commercial agreements (`n=260` official test rows):
  - `contract_qa`: ALL 80 rows (39 Yes / 41 No)
  - `maud_ordinary_course`: 60 stratified rows (ALL 18 rare 'No' + 42 'Yes')
  - `maud_neg_interim`: 60 stratified rows (ALL 20 rare 'Only specified' + 40 'All')
  - `maud_change_in_law`: 60 stratified rows (ALL 12 rare 'No' + 48 'Yes')

Compares `fast_only`, `decflow` uncertainty cascade -> `gemini-4-helium:low`, `full_sota`,
and random-escalation null with per-task macro-F1 and paired bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import random

from common import (
    DATA_DIR, RESULTS_DIR, binary_metrics, decide, extract_json_obj, generate,
    latency_stats, paired_bootstrap_diff, usage_usd,
)

MAUD_SPECS = [
    (
        "maud_ordinary_course",
        "maud_buyer_consent_requirement__ordinary_course___test.tsv",
        "If Buyer's consent for the company's ordinary business operations is required, are there limitations on Buyer's right to condition, withhold, or delay consent?",
        {"A": "Yes. Consent may not be unreasonably withheld, conditioned, or delayed.", "B": "No limitation stated."},
        "A",  # positive label
    ),
    (
        "maud_neg_interim",
        "maud_application_of_buyer_consent_requirement__negative_interim_covenant___test.tsv",
        "What negative interim covenants does the requirement of Buyer consent apply to?",
        {"A": "Applies ONLY to specified negative covenants.", "B": "Applies to ALL negative covenants."},
        "B",
    ),
    (
        "maud_change_in_law",
        "maud_change_in_law__subject_to_disproportionate_impact_modifier__test.tsv",
        "Do changes in law that have a disproportionate impact qualify for Material Adverse Effect (MAE)?",
        {"A": "No.", "B": "Yes."},
        "B",
    ),
]


def load_all(seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    lb = DATA_DIR / "legalbench"
    out = []

    # 1. contract_qa (ALL 80)
    with (lb / "contract_qa__test.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.append({
                "task": "contract_qa",
                "id": f"cqa_{r['index']}",
                "question": r["question"].strip(),
                "text": r["text"].strip(),
                "options": {"Yes": "Yes, the clause discusses/establishes this.", "No": "No, the clause does not."},
                "gold": 1 if r["answer"].strip().lower().startswith("y") else 0,
                "pos_key": "Yes",
            })

    # 2. 3 MAUD tasks (keep ALL minority rows + sample majority to 60/task)
    for tname, fname, qtext, opts, pos_key in MAUD_SPECS:
        rows = list(csv.DictReader((lb / fname).open(), delimiter="\t"))
        pos_rows = [r for r in rows if r["answer"].strip() == pos_key]
        neg_rows = [r for r in rows if r["answer"].strip() != pos_key]
        rng.shuffle(pos_rows)
        rng.shuffle(neg_rows)
        if len(pos_rows) <= len(neg_rows):
            picked = pos_rows + neg_rows[: max(0, 60 - len(pos_rows))]
        else:
            picked = neg_rows + pos_rows[: max(0, 60 - len(neg_rows))]
        for r in picked:
            out.append({
                "task": tname,
                "id": f"{tname}_{r['index']}",
                "question": qtext,
                "text": r["text"].strip(),
                "options": opts,
                "gold": 1 if r["answer"].strip() == pos_key else 0,
                "pos_key": pos_key,
            })
    return out


def process_item(item: dict) -> dict:
    ctx = f"QUESTION: {item['question']}\n\nCONTRACT EXCERPT:\n{item['text']}"
    opts = item["options"]
    keys = list(opts.keys())
    pos_key = item["pos_key"]

    # Fast decision call: Choice + Noul agreement check
    qs = {
        "ans": {
            "type": "choice",
            "instructions": f"{item['question']} Decide STRICTLY from the contract excerpt, paying close attention to carve-outs, provisos ('provided, however', 'provided, further'), and cross-references.",
            "criteria": opts,
        },
        "pos_noul": {
            "type": "noul",
            "instructions": f"{item['question']} Specifically: is option '{pos_key}' ({opts[pos_key]}) true?",
        },
    }
    ans, fu, ft, _ = decide(ctx, qs)
    ch = ans.get("ans", {})
    probs = ch.get("probabilities", {}) or {}
    fast_key = str(ch.get("choice", keys[0])).strip()
    fast_pred = 1 if fast_key == pos_key else 0
    p_pos = float(probs.get(pos_key, ans.get("pos_noul", {}).get("noul", 0.5)))
    p_noul = float(ans.get("pos_noul", {}).get("noul", 0.5))
    # Agreement uncertainty: margin of Choice + distance from 0.5 of Noul
    sp = sorted(probs.values(), reverse=True)
    margin = (sp[0] - sp[1]) if len(sp) >= 2 else abs(p_pos - 0.5) * 2
    noul_pred = 1 if p_noul >= 0.5 else 0
    disagree = (noul_pred != fast_pred)

    # Full SOTA frontier (gemini-4-helium:low)
    f_prompt = (
        f"Read the contract excerpt and answer the question strictly from the text (watch provisos, carve-outs, and exceptions).\n"
        f"QUESTION: {item['question']}\n"
        f"OPTIONS: {json.dumps(opts)}\n"
        f"Output ONLY JSON: {{\"answer\": \"{keys[0]}\" | \"{keys[1]}\"}}\n\n"
        f"CONTRACT EXCERPT:\n{item['text']}"
    )
    ftxt, full_u, full_t, _ = generate(f_prompt, model="gemini-4-helium", thinking_level="low")
    fobj = extract_json_obj(ftxt) or {}
    full_key = str(fobj.get("answer", keys[0])).strip()
    full_pred = 1 if full_key.lower() == pos_key.lower() else 0

    return {
        "task": item["task"],
        "id": item["id"],
        "chars": len(item["text"]),
        "gold": item["gold"],
        "fast_pred": fast_pred,
        "p_pos": round(p_pos, 4),
        "p_noul": round(p_noul, 4),
        "margin": round(margin, 4),
        "disagree": disagree,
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

    items = load_all()
    print(f"Running Procurement / Commercial Contracts (contract_qa + 3 MAUD tasks, n={len(items)} official test rows)...")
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

    print(f"\n=== Procurement / Commercial Deal Terms (n={len(rows)}) ===")
    print(f"  fast_only: {binary_metrics(golds, fast_p)} $/1k={fast_usd:.3f} lat={fast_lat}")
    print(f"  full_sota: {binary_metrics(golds, full_p)} $/1k={full_usd:.3f} thought={sum(r['full_thought'] for r in rows)} lat={full_lat}")
    bv_ff = paired_bootstrap_diff(golds, fast_p, full_p, lambda g, p: binary_metrics(g, p)["macro_f1"])
    print(f"  fast vs full_sota (mF1): diff={bv_ff['diff']:+.4f} CI={bv_ff['ci95']} p={bv_ff['p_a_gt_b']}")

    print("\n--- Per-Task Breakdown (macro-F1 / acc) ---")
    per_task = {}
    for tn in ["contract_qa", "maud_ordinary_course", "maud_neg_interim", "maud_change_in_law"]:
        sub = [r for r in rows if r["task"] == tn]
        gs = [r["gold"] for r in sub]
        mf = binary_metrics(gs, [r["fast_pred"] for r in sub])
        mfl = binary_metrics(gs, [r["full_pred"] for r in sub])
        per_task[tn] = {"n": len(sub), "fast_mF1": mf["macro_f1"], "full_mF1": mfl["macro_f1"], "fast_acc": mf["acc"], "full_acc": mfl["acc"]}
        print(f"  {tn:24s} (n={len(sub):2d}): fast mF1={mf['macro_f1']:.3f} acc={mf['acc']:.3f} | full mF1={mfl['macro_f1']:.3f} acc={mfl['acc']:.3f}")

    print("\n--- Pareto Curve (decflow cascade) ---")
    curve = []
    for label, esc_fn in [
        ("disagree", lambda r: r["disagree"]),
        ("m<0.30", lambda r: r["margin"] < 0.30),
        ("m<0.50", lambda r: r["margin"] < 0.50),
        ("m<0.70", lambda r: r["margin"] < 0.70),
        ("disagree|m<0.40", lambda r: r["disagree"] or r["margin"] < 0.40),
        ("disagree|m<0.60", lambda r: r["disagree"] or r["margin"] < 0.60),
    ]:
        preds = [r["full_pred"] if esc_fn(r) else r["fast_pred"] for r in rows]
        n_esc = sum(1 for r in rows if esc_fn(r))
        usd = 1000 * sum(r["fast_usd"] + (r["full_usd"] if esc_fn(r) else 0.0) for r in rows) / len(rows)
        lat = latency_stats([r["fast_t"] + (r["full_t"] if esc_fn(r) else 0.0) for r in rows])
        m = binary_metrics(golds, preds)
        bv_full = paired_bootstrap_diff(golds, preds, full_p, lambda g, p: binary_metrics(g, p)["macro_f1"])
        rng = random.Random(42)
        rf1s = []
        for _ in range(200):
            idxs = set(rng.sample(range(len(rows)), n_esc))
            rp = [rows[i]["full_pred"] if i in idxs else rows[i]["fast_pred"] for i in range(len(rows))]
            rf1s.append(binary_metrics(golds, rp)["macro_f1"])
        rmean = round(sum(rf1s) / len(rf1s), 4)
        curve.append({"rule": label, "esc": n_esc, "esc_pct": round(100*n_esc/len(rows), 1), "metrics": m, "usd_1k": round(usd, 3), "lat": lat, "vs_full": bv_full, "rand_null_mF1": rmean})
        print(f"  {label:18s} esc={n_esc:3d}/{len(rows)} ({100*n_esc/len(rows):4.1f}%) acc={m['acc']:.4f} mF1={m['macro_f1']:.4f} (rand={rmean:.4f}) $/1k={usd:.3f} p50={lat['p50_s']:.2f}s vsFull={bv_full['diff']:+.4f}{bv_full['ci95']}")

    out = RESULTS_DIR / f"procurement_maud_{args.tag}.json"
    out.write_text(json.dumps({
        "dataset": "LegalBench contract_qa + 3 MAUD tasks", "n": len(rows),
        "fast": binary_metrics(golds, fast_p), "fast_usd_1k": round(fast_usd, 3), "fast_lat": fast_lat,
        "full": binary_metrics(golds, full_p), "full_usd_1k": round(full_usd, 3), "full_lat": full_lat,
        "fast_vs_full": bv_ff, "per_task": per_task, "curve": curve, "rows": rows,
    }, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
