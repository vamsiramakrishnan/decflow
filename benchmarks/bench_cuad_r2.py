"""Round 2 Benchmark A: CUAD v1 — Non-Truncating Hierarchical Per-Check Slicing.

Mirrors `crates/decflow-core/src/{chunker,cascade}.rs` Round 2 upgrades:
  - Overlapping chunks (`chunk_chars=1400, overlap=150`)
  - Balanced FULL-TEXT coarse section grouping (ZERO character truncation!)
  - Per-flagged-check quota scoring (`slice_per_check_k=3`, coalesced into <=64-Q calls)
  - Optional Stage-B fine-chunk refinement when kept coarse text > 12k chars
  - Configurable `[noul_esc_low, noul_esc_high]` band

Compares `r2_hier_per_check` directly against `fast_only`, `r1_sliced`, `unsliced`,
and `full_sota` (`gemini-4-helium:low`), reporting contract-clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import re

import bench_cuad as bc
from common import (
    RESULTS_DIR, binary_metrics, decide, extract_json_obj, generate,
    latency_stats, paired_bootstrap_diff, pr_auc, usage_usd,
)

CLAUSE_DESC = dict(bc.CLAUSES)
ALL_KEYS = [k for k, _ in bc.CLAUSES]


def split_chunks_overlap(text: str, max_chars: int = 1400, overlap: int = 150) -> list[str]:
    base = bc.split_chunks_decflow(text, chunk_size=max_chars)
    if overlap <= 0 or len(base) <= 1:
        return base
    out = [base[0]]
    for i in range(1, len(base)):
        prev = base[i - 1]
        tail = prev[-overlap:] if len(prev) > overlap else prev
        sp = tail.find(" ")
        if len(prev) > overlap and sp != -1 and tail[sp:].strip():
            tail = tail[sp:].strip()
        out.append(f"{tail}\n{base[i]}" if tail else base[i])
    return out


def group_balanced(chunks: list[str], max_groups: int = 40) -> list[tuple[list[int], str]]:
    if not chunks:
        return []
    step = max(1, math.ceil(len(chunks) / max(1, max_groups)))
    groups = []
    for s in range(0, len(chunks), step):
        idxs = list(range(s, min(len(chunks), s + step)))
        txt = "\n\n".join(f"[CHUNK {i}]\n{chunks[i]}" for i in idxs)
        groups.append((idxs, txt))
    return groups


def hierarchical_slice_for_checks(
    text: str,
    flagged: list[str],
    max_q: int = 40,
    k_quota: int = 3,
    th: float = 0.20,
    window: int = 1,
) -> tuple[str, float, float]:
    """Non-truncating Stage-A (+ optional Stage-B) per-check slice retrieval."""
    if len(text) <= 16000 or not flagged:
        return text, 0.0, 0.0

    chunks = split_chunks_overlap(text, max_chars=1400, overlap=150)
    if len(chunks) <= 3:
        return text, 0.0, 0.0

    if len(chunks) <= max_q:
        groups = [([i], f"[CHUNK {i}]\n{c}") for i, c in enumerate(chunks)]
        direct_fine = True
    else:
        groups = group_balanced(chunks, max_groups=max_q)
        direct_fine = False

    coarse_input = "\n\n".join(f"[SEC {gi}]\n{gtxt}" for gi, (_, gtxt) in enumerate(groups))
    tot_usd = 0.0
    tot_t = 0.0
    selected_groups: set[int] = set()
    checks_per_batch = max(1, 64 // max(1, len(groups)))

    for s in range(0, len(flagged), checks_per_batch):
        batch = flagged[s : s + checks_per_batch]
        qs = {}
        for bi, ck in enumerate(batch):
            desc = CLAUSE_DESC[ck]
            for gi in range(len(groups)):
                qs[f"k{bi}_g{gi}"] = {
                    "type": "noul",
                    "instructions": (
                        f"Does [SEC {gi}] contain evidence (including exceptions, carve-outs, "
                        f"definitions, negations, or cross-references) relevant to `{ck}`: {desc}?"
                    ),
                }
        ans, u, dt, _ = decide(coarse_input, qs)
        tot_usd += usage_usd("gemini-decision-2", u)
        tot_t += dt

        for bi in range(len(batch)):
            scored = sorted(
                [(float(ans.get(f"k{bi}_g{gi}", {}).get("noul", 0.0)), gi) for gi in range(len(groups))],
                key=lambda x: -x[0],
            )
            hits = [gi for p, gi in scored[:k_quota] if p >= th]
            if not hits and scored:
                hits = [scored[0][1]]
            selected_groups.update(hits)

    if direct_fine:
        exp_g: set[int] = set()
        for gi in selected_groups:
            for j in range(max(0, gi - window), min(len(groups), gi + window + 1)):
                exp_g.add(j)
        selected_groups = exp_g

    keep_chunks: set[int] = set()
    for gi in selected_groups:
        keep_chunks.update(groups[gi][0])

    # Stage B fine refinement when coarse kept text > 12k chars and fits <= max_q fine chunks
    kept_chars = sum(len(chunks[ci]) for ci in keep_chunks)
    if not direct_fine and kept_chars > 12_000 and 4 < len(keep_chunks) <= max_q:
        fine_list = sorted(keep_chunks)
        fine_input = "\n\n".join(f"[CHUNK {ci}]\n{chunks[ci]}" for ci in fine_list)
        refined: set[int] = set()
        c_batch = max(1, 64 // max(1, len(fine_list)))
        for s in range(0, len(flagged), c_batch):
            batch = flagged[s : s + c_batch]
            qs = {}
            for bi, ck in enumerate(batch):
                desc = CLAUSE_DESC[ck]
                for ci in fine_list:
                    qs[f"f{bi}_c{ci}"] = {
                        "type": "noul",
                        "instructions": (
                            f"Is [CHUNK {ci}] directly relevant evidence (or carve-out/definition) "
                            f"for `{ck}`: {desc}?"
                        ),
                    }
            ans, u, dt, _ = decide(fine_input, qs)
            tot_usd += usage_usd("gemini-decision-2", u)
            tot_t += dt
            for bi in range(len(batch)):
                scored = sorted(
                    [(float(ans.get(f"f{bi}_c{ci}", {}).get("noul", 0.0)), ci) for ci in fine_list],
                    key=lambda x: -x[0],
                )
                hits = [ci for p, ci in scored[:k_quota] if p >= th]
                if not hits and scored:
                    hits = [scored[0][1]]
                for h in hits:
                    for j in range(max(0, h - window), min(len(chunks), h + window + 1)):
                        refined.add(j)
        if refined:
            keep_chunks = refined

    sliced = "\n\n---\n\n".join(f"[CHUNK {ci}]\n{chunks[ci]}" for ci in sorted(keep_chunks))
    return sliced, tot_usd, tot_t


def eval_doc_band(doc: dict, lo: float, hi: float, k_quota: int = 3, frontier_model: str = "gemini-4-helium") -> dict:
    # Base cached fast + full (and R1 sliced for comparison)
    base = bc.process_doc(doc)
    text = doc["paragraphs"][0]["context"]
    flagged = [k for k in ALL_KEYS if lo <= base["fast_p"][k] <= hi]
    if not flagged:
        return {
            "base": base,
            "flagged": [],
            "r2_pred": {k: (1 if base["fast_p"][k] >= 0.5 else 0) for k in ALL_KEYS},
            "r2_usd": base["fast_usd"],
            "r2_t": base["fast_t"],
            "r2_sent_chars": 0,
            "r2_slice_usd": 0.0,
            "r2_front_usd": 0.0,
        }

    sliced_txt, sl_usd, sl_t = hierarchical_slice_for_checks(text, flagged, k_quota=k_quota)
    prompt = bc.build_frontier_prompt(flagged, sliced_txt)
    ftxt, fusage, ft, _ = generate(prompt, model=frontier_model, thinking_level="low")
    fobj = extract_json_obj(ftxt) or {}
    r2_pred = {}
    for k in ALL_KEYS:
        if k in flagged:
            r2_pred[k] = 1 if str(fobj.get(k, "no")).strip().lower().startswith("y") else 0
        else:
            r2_pred[k] = 1 if base["fast_p"][k] >= 0.5 else 0
    front_usd = usage_usd(frontier_model, fusage)
    return {
        "base": base,
        "flagged": flagged,
        "r2_pred": r2_pred,
        "r2_usd": base["fast_usd"] + sl_usd + front_usd,
        "r2_t": base["fast_t"] + sl_t + ft,
        "r2_sent_chars": len(sliced_txt),
        "r2_slice_usd": sl_usd,
        "r2_front_usd": front_usd,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--tag", default="r2")
    ap.add_argument("--k-quota", type=int, default=3)
    ap.add_argument("--frontier-model", default="gemini-4-helium")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev, test = bc.sample_cuad_splits()
    docs = dev if args.split == "dev" else test
    print(f"Running CUAD {args.split} ({args.tag}) — Non-Truncating Hierarchical Per-Check Slicing (k={args.k_quota}, frontier={args.frontier_model})...")

    bands = [(0.20, 0.80), (0.10, 0.90), (0.05, 0.95)]
    summary = {"split": args.split, "tag": args.tag, "k_quota": args.k_quota, "frontier_model": args.frontier_model, "bands": []}

    # First ensure base rows exist cleanly (cached!)
    bases = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(bc.process_doc, d) for d in docs]):
            bases.append(f.result())

    golds = [b["gold"][k] for b in bases for k in ALL_KEYS]
    groups = [b["title"] for b in bases for _ in ALL_KEYS]
    fast_ps = [b["fast_p"][k] for b in bases for k in ALL_KEYS]
    fast_preds = [1 if p >= 0.5 else 0 for p in fast_ps]
    full_preds = [b["full_pred"][k] for b in bases for k in ALL_KEYS]

    fast_usd = sum(b["fast_usd"] for b in bases)
    full_usd = sum(b["full_usd"] for b in bases)
    print(f"\n=== CUAD {args.split} ({args.tag}) Baselines (n={len(docs)} docs, {len(golds)} pairs, pos={sum(golds)}) ===")
    print(f"  fast_only:            mF1={binary_metrics(golds, fast_preds)['macro_f1']:.4f} PR-AUC={pr_auc(golds, fast_ps):.4f} $/1k={1000*fast_usd/len(golds):.3f} p50={latency_stats([b['fast_t'] for b in bases])['p50_s']:.3f}s")
    print(f"  full_sota (helium:l): mF1={binary_metrics(golds, full_preds)['macro_f1']:.4f} $/1k={1000*full_usd/len(golds):.3f} p50={latency_stats([b['full_t'] for b in bases])['p50_s']:.3f}s")

    print("\n--- Round 2 Hierarchical Per-Check Slicing vs Round 1 Sliced vs Unsliced ---")
    for lo, hi in bands:
        res = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(eval_doc_band, d, lo, hi, args.k_quota, args.frontier_model) for d in docs]):
                res.append(f.result())
        # Align order by title
        res.sort(key=lambda x: x["base"]["title"])
        gs = [r["base"]["gold"][k] for r in res for k in ALL_KEYS]
        gr = [r["base"]["title"] for r in res for _ in ALL_KEYS]
        fp = [r["base"]["full_pred"][k] for r in res for k in ALL_KEYS]
        r2p = [r["r2_pred"][k] for r in res for k in ALL_KEYS]
        r1_pt = bc.eval_band([r["base"] for r in res], lo, hi, use_sliced=True, th=0.50)
        un_pt = bc.eval_band([r["base"] for r in res], lo, hi, use_sliced=False, th=0.50)

        m_r2 = binary_metrics(gs, r2p)
        bv = paired_bootstrap_diff(gs, r2p, fp, lambda g, p: binary_metrics(g, p)["macro_f1"], groups=gr)
        bv_r1 = paired_bootstrap_diff(gs, r2p, r1_pt["_preds"], lambda g, p: binary_metrics(g, p)["macro_f1"], groups=gr)
        r2_usd_1k = 1000 * sum(r["r2_usd"] for r in res) / len(gs)
        esc_docs = sum(1 for r in res if r["flagged"])
        esc_pairs = sum(len(r["flagged"]) for r in res)
        raw_esc_c = sum(r["base"]["chars"] for r in res if r["flagged"])
        sent_esc_c = sum(r["r2_sent_chars"] for r in res if r["flagged"])
        saved_pct = round(100 * (1 - sent_esc_c / raw_esc_c), 1) if raw_esc_c else 0.0
        lats = latency_stats([r["r2_t"] for r in res])

        print(
            f"  [{lo:.2f},{hi:.2f}] esc={esc_pairs:2d}/{len(gs)} ({esc_docs:2d}/{len(docs)}d) | "
            f"R1_sl={r1_pt['metrics']['macro_f1']:.4f}(${r1_pt['usd_per_1k_pairs']:.2f}) | "
            f"UNSL={un_pt['metrics']['macro_f1']:.4f}(${un_pt['usd_per_1k_pairs']:.2f}) | "
            f"R2={m_r2['macro_f1']:.4f}(${r2_usd_1k:.2f}, saved={saved_pct:4.1f}%, p50={lats['p50_s']:.2f}s) "
            f"vsFull={bv['diff']:+.4f}{bv['ci95']} vsR1={bv_r1['diff']:+.4f}{bv_r1['ci95']}"
        )

        # Length bucket breakdown for R2 vs R1 vs full
        bk_str = []
        for bk in ("le16k", "16k_60k", "gt60k"):
            sub = [r for r in res if r["base"]["bucket"] == bk]
            if not sub:
                continue
            sgs = [r["base"]["gold"][k] for r in sub for k in ALL_KEYS]
            sr2 = [r["r2_pred"][k] for r in sub for k in ALL_KEYS]
            sfp = [r["base"]["full_pred"][k] for r in sub for k in ALL_KEYS]
            sr1 = [r["base"]["sliced_pred"][k] if lo <= r["base"]["fast_p"][k] <= hi else (1 if r["base"]["fast_p"][k] >= 0.5 else 0) for r in sub for k in ALL_KEYS]
            bk_str.append(f"{bk}: R1={binary_metrics(sgs,sr1)['macro_f1']:.3f} R2={binary_metrics(sgs,sr2)['macro_f1']:.3f} full={binary_metrics(sgs,sfp)['macro_f1']:.3f}")
        print("      " + " | ".join(bk_str))

        summary["bands"].append({
            "band": [lo, hi],
            "esc_pairs": esc_pairs,
            "esc_docs": esc_docs,
            "r1_sliced_mF1": r1_pt["metrics"]["macro_f1"],
            "r1_sliced_usd_1k": r1_pt["usd_per_1k_pairs"],
            "unsliced_mF1": un_pt["metrics"]["macro_f1"],
            "unsliced_usd_1k": un_pt["usd_per_1k_pairs"],
            "r2_metrics": m_r2,
            "r2_usd_1k": round(r2_usd_1k, 3),
            "r2_saved_pct": saved_pct,
            "r2_latency": lats,
            "vs_full": bv,
            "vs_r1_sliced": bv_r1,
            "buckets": bk_str,
        })

    out = RESULTS_DIR / f"cuad_{args.split}_{args.tag}.json"
    summary["fast"] = binary_metrics(golds, fast_preds)
    summary["fast_pr_auc"] = pr_auc(golds, fast_ps)
    summary["fast_usd_1k"] = round(1000 * fast_usd / len(golds), 3)
    summary["full"] = binary_metrics(golds, full_preds)
    summary["full_usd_1k"] = round(1000 * full_usd / len(golds), 3)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
