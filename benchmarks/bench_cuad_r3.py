"""Round 3 Benchmark A: CUAD v1 Held-Out Verification — Preamble-Anchored Framed Slicing.

Evaluates the exact Round 3 `decflow-core/src/cascade.rs` algorithm:
  - Overlapping chunks (1400c, 150c overlap)
  - Balanced full-text coarse sections (ZERO character truncation!)
  - Per-flagged-check quota scoring (`k_quota=3`)
  - `chunk[0]` preamble anchor + explicit partial-excerpt confirmation-bias guard
  - Configurable `[noul_esc_low, noul_esc_high]` (default `[0.10, 0.90]` chosen from dev)

Runs on `--split test` (24 untouched unseen contracts x 8 clauses = 192 unseen pairs!)
and compares honestly against `fast_only`, `r1_sliced`, `r2_no_preamble`, `unsliced`, and `full_sota`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

import bench_cuad as bc
import bench_cuad_r2 as b2
from common import (
    RESULTS_DIR, binary_metrics, extract_json_obj, generate,
    latency_stats, paired_bootstrap_diff, pr_auc, usage_usd,
)

ALL = [k for k, _ in bc.CLAUSES]


def eval_doc_r3(doc: dict, lo: float, hi: float, k_quota: int = 3) -> dict:
    base = bc.process_doc(doc)
    text = doc["paragraphs"][0]["context"]
    flagged = [k for k in ALL if lo <= base["fast_p"][k] <= hi]
    if not flagged:
        pred = {k: (1 if base["fast_p"][k] >= 0.5 else 0) for k in ALL}
        return {
            "base": base, "flagged": [],
            "r2_pred": pred, "r2_usd": base["fast_usd"], "r2_t": base["fast_t"],
            "r3_pred": pred, "r3_usd": base["fast_usd"], "r3_t": base["fast_t"],
            "r3_sent_chars": 0,
        }

    sl_txt, sl_usd, sl_t = b2.hierarchical_slice_for_checks(text, flagged, k_quota=k_quota)

    # R2 (no preamble / no partial-excerpt guard)
    t2, u2, dt2, _ = generate(bc.build_frontier_prompt(flagged, sl_txt), model="gemini-4-helium", thinking_level="low")
    o2 = extract_json_obj(t2) or {}
    r2_pred = {
        k: ((1 if str(o2.get(k, "no")).strip().lower().startswith("y") else 0) if k in flagged else (1 if base["fast_p"][k] >= 0.5 else 0))
        for k in ALL
    }

    # R3 (exact `cascade.rs` Round 3: preamble anchor + partial-excerpt framing guard!)
    chunks0 = b2.split_chunks_overlap(text, 1400, 150)
    was_sliced = len(text) > 16000 and len(sl_txt) < len(text)
    preamble_anchor = (
        f"[DOC PREAMBLE / CHUNK 0]\n{chunks0[0]}\n\n---\n\n"
        if (was_sliced and "[CHUNK 0]" not in sl_txt)
        else ""
    )
    framed = (
        (
            "IMPORTANT: The excerpts below are selected from a longer document (plus preamble when anchored). "
            "Do NOT infer a positive label from isolated references, boilerplate, or defined terms alone; "
            "only affirm a check when the excerpt unambiguously establishes it.\n\n"
        )
        if was_sliced
        else ""
    ) + preamble_anchor + sl_txt

    t3, u3, dt3, _ = generate(bc.build_frontier_prompt(flagged, framed), model="gemini-4-helium", thinking_level="low")
    o3 = extract_json_obj(t3) or {}
    r3_pred = {
        k: ((1 if str(o3.get(k, "no")).strip().lower().startswith("y") else 0) if k in flagged else (1 if base["fast_p"][k] >= 0.5 else 0))
        for k in ALL
    }

    return {
        "base": base, "flagged": flagged,
        "r2_pred": r2_pred, "r2_usd": base["fast_usd"] + sl_usd + usage_usd("gemini-4-helium", u2), "r2_t": base["fast_t"] + sl_t + dt2,
        "r3_pred": r3_pred, "r3_usd": base["fast_usd"] + sl_usd + usage_usd("gemini-4-helium", u3), "r3_t": base["fast_t"] + sl_t + dt3,
        "r3_sent_chars": len(framed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--tag", default="r3")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev, test = bc.sample_cuad_splits()
    docs = dev if args.split == "dev" else test
    print(f"Running CUAD {args.split} ({args.tag}) — R1 vs R2 vs R3 (preamble+framed) vs Unsliced vs Full ({len(docs)} docs, {len(docs)*len(ALL)} pairs)...")

    out_bands = []
    for lo, hi in [(0.20, 0.80), (0.10, 0.90)]:
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(eval_doc_r3, d, lo, hi, 3) for d in docs]):
                rows.append(f.result())
        rows.sort(key=lambda r: r["base"]["title"])

        gs = [r["base"]["gold"][k] for r in rows for k in ALL]
        gr = [r["base"]["title"] for r in rows for _ in ALL]
        fast_ps = [r["base"]["fast_p"][k] for r in rows for k in ALL]
        fast_p = [1 if p >= 0.5 else 0 for p in fast_ps]
        full_p = [r["base"]["full_pred"][k] for r in rows for k in ALL]
        r2_p = [r["r2_pred"][k] for r in rows for k in ALL]
        r3_p = [r["r3_pred"][k] for r in rows for k in ALL]
        r1_pt = bc.eval_band([r["base"] for r in rows], lo, hi, use_sliced=True, th=0.50)
        un_pt = bc.eval_band([r["base"] for r in rows], lo, hi, use_sliced=False, th=0.50)

        fast_usd = 1000 * sum(r["base"]["fast_usd"] for r in rows) / len(gs)
        full_usd = 1000 * sum(r["base"]["full_usd"] for r in rows) / len(gs)
        r2_usd = 1000 * sum(r["r2_usd"] for r in rows) / len(gs)
        r3_usd = 1000 * sum(r["r3_usd"] for r in rows) / len(gs)
        esc_p = sum(len(r["flagged"]) for r in rows)
        esc_d = sum(1 for r in rows if r["flagged"])
        raw_c = sum(r["base"]["chars"] for r in rows if r["flagged"])
        sent_c = sum(r["r3_sent_chars"] for r in rows if r["flagged"])
        saved = round(100 * (1 - sent_c / raw_c), 1) if raw_c else 0.0

        bv_r3_full = paired_bootstrap_diff(gs, r3_p, full_p, lambda g, p: binary_metrics(g, p)["macro_f1"], groups=gr)
        bv_r3_r1 = paired_bootstrap_diff(gs, r3_p, r1_pt["_preds"], lambda g, p: binary_metrics(g, p)["macro_f1"], groups=gr)
        bv_r3_r2 = paired_bootstrap_diff(gs, r3_p, r2_p, lambda g, p: binary_metrics(g, p)["macro_f1"], groups=gr)

        if lo == 0.10:
            print(f"\n=== CUAD {args.split} Baselines (pos={sum(gs)}/{len(gs)}) ===")
            print(f"  fast_only: mF1={binary_metrics(gs,fast_p)['macro_f1']:.4f} PR-AUC={pr_auc(gs,fast_ps):.4f} $/1k={fast_usd:.3f} p50={latency_stats([r['base']['fast_t'] for r in rows])['p50_s']:.3f}s")
            print(f"  full_sota: mF1={binary_metrics(gs,full_p)['macro_f1']:.4f} $/1k={full_usd:.3f} p50={latency_stats([r['base']['full_t'] for r in rows])['p50_s']:.3f}s")

        print(f"\n--- Band [{lo:.2f}, {hi:.2f}] esc={esc_p}/{len(gs)} ({esc_d}/{len(docs)}d) saved={saved}% ---")
        print(f"  R1_sliced (union/trunc):  mF1={r1_pt['metrics']['macro_f1']:.4f} $/1k={r1_pt['usd_per_1k_pairs']:.3f} p50={r1_pt['latency']['p50_s']:.2f}s")
        print(f"  R2_hier (no preamble):    mF1={binary_metrics(gs,r2_p)['macro_f1']:.4f} $/1k={r2_usd:.3f} p50={latency_stats([r['r2_t'] for r in rows])['p50_s']:.2f}s")
        print(f"  R3_hier+preamble+framed:  mF1={binary_metrics(gs,r3_p)['macro_f1']:.4f} $/1k={r3_usd:.3f} p50={latency_stats([r['r3_t'] for r in rows])['p50_s']:.2f}s vsFull={bv_r3_full['diff']:+.4f}{bv_r3_full['ci95']} vsR1={bv_r3_r1['diff']:+.4f}{bv_r3_r1['ci95']} vsR2={bv_r3_r2['diff']:+.4f}{bv_r3_r2['ci95']}")
        print(f"  UNSL_helium:              mF1={un_pt['metrics']['macro_f1']:.4f} $/1k={un_pt['usd_per_1k_pairs']:.3f} p50={un_pt['latency']['p50_s']:.2f}s")
        for bk in ("le16k", "16k_60k", "gt60k"):
            sub = [r for r in rows if r["base"]["bucket"] == bk]
            if not sub: continue
            sgs = [r["base"]["gold"][k] for r in sub for k in ALL]
            sr1 = [r["base"]["sliced_pred"][k] if lo <= r["base"]["fast_p"][k] <= hi else (1 if r["base"]["fast_p"][k] >= 0.5 else 0) for r in sub for k in ALL]
            sr3 = [r["r3_pred"][k] for r in sub for k in ALL]
            sfp = [r["base"]["full_pred"][k] for r in sub for k in ALL]
            print(f"    {bk:7s} (pos={sum(sgs):2d}/{len(sgs):2d}): R1={binary_metrics(sgs,sr1)['macro_f1']:.3f} R3={binary_metrics(sgs,sr3)['macro_f1']:.3f} full={binary_metrics(sgs,sfp)['macro_f1']:.3f}")

        out_bands.append({
            "band": [lo, hi],
            "esc_pairs": esc_p,
            "esc_docs": esc_d,
            "saved_pct": saved,
            "fast": binary_metrics(gs, fast_p),
            "fast_usd_1k": round(fast_usd, 3),
            "full": binary_metrics(gs, full_p),
            "full_usd_1k": round(full_usd, 3),
            "r1_sliced_mF1": r1_pt["metrics"]["macro_f1"],
            "r1_usd_1k": r1_pt["usd_per_1k_pairs"],
            "r2_mF1": binary_metrics(gs, r2_p)["macro_f1"],
            "r2_usd_1k": round(r2_usd, 3),
            "r3_metrics": binary_metrics(gs, r3_p),
            "r3_usd_1k": round(r3_usd, 3),
            "r3_lat": latency_stats([r["r3_t"] for r in rows]),
            "unsliced_mF1": un_pt["metrics"]["macro_f1"],
            "unsliced_usd_1k": un_pt["usd_per_1k_pairs"],
            "vs_full": bv_r3_full,
            "vs_r1": bv_r3_r1,
            "vs_r2": bv_r3_r2,
        })

    out = RESULTS_DIR / f"cuad_{args.split}_{args.tag}.json"
    out.write_text(json.dumps({"split": args.split, "tag": args.tag, "bands": out_bands}, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
