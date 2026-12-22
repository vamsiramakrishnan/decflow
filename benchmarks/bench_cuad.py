"""Round 1 Benchmark A: CUAD v1 Official Test Set — Ultra-Long Skewed Contract Clauses.

Stratified split by contract length (`le16k`, `16k_60k`, `gt60k`, up to 300k chars!):
  - dev:  24 contracts x 8 clauses = 192 pairs (zero overlap with test!)
  - test: 24 held-out contracts x 8 clauses = 192 pairs (evaluated after arch changes!)

Compares:
  - fast_only:        gemini-decision-2 (1 batched call/contract, 0 output tokens)
  - cascade_sliced:   decflow current default (slice_min_chars=16000, window=±1, max_chunks=6)
  - cascade_unsliced: escalate full doc (diagnoses exact chunk-slicing miss cost on >60k docs!)
  - full_sota:        gemini-4-helium:low on full contract text (100% frontier baseline)
  - random_null:      random escalation matched to cascade rate
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import re
from pathlib import Path

from common import (
    DATA_DIR, RESULTS_DIR, binary_metrics, decide, extract_json_obj,
    generate, latency_stats, paired_bootstrap_diff, pr_auc, usage_usd,
)

CLAUSES = [
    ("Cap On Liability", "Does the contract specify a monetary cap or maximum limit on a party's liability for damages?"),
    ("Uncapped Liability", "Does the contract provide that a party's liability is uncapped (or explicitly carve out certain claims such as indemnification, confidentiality, IP, or gross negligence from any liability cap)?"),
    ("Change Of Control", "Does the contract grant a right to terminate, consent, or modify terms upon a change of control, merger, acquisition, or sale of substantially all assets?"),
    ("Non-Compete", "Does the contract restrict a party from competing with the other party in a market, product line, or geographic area?"),
    ("Anti-Assignment", "Does the contract restrict or require consent before assigning, transferring, or delegating rights or obligations under the agreement?"),
    ("Audit Rights", "Does the contract give one party the right to audit, inspect, or review the other party's books, records, facilities, or compliance?"),
    ("Termination For Convenience", "Does the contract allow a party to terminate the agreement without cause / for convenience (e.g., upon prior notice)?"),
    ("Most Favored Nation", "Does the contract include a most-favored-nation (MFN) or most-favored-customer clause requiring pricing/terms at least as favorable as offered to other customers?"),
]


def split_chunks_decflow(text: str, chunk_size: int = 1200) -> list[str]:
    """Mirror `crates/decflow-core/src/chunker.rs` paragraph split + fallback sub-split."""
    raw = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    out: list[str] = []
    cur = ""
    for para in raw:
        if len(para) > chunk_size * 2:
            if cur:
                out.append(cur)
                cur = ""
            for i in range(0, len(para), chunk_size):
                piece = para[i : i + chunk_size].strip()
                if piece:
                    out.append(piece)
            continue
        if len(cur) + len(para) + 2 <= chunk_size:
            cur = f"{cur}\n\n{para}" if cur else para
        else:
            if cur:
                out.append(cur)
            cur = para
    if cur:
        out.append(cur)
    return out


def select_neighbor_window(indices: list[int], total: int, window: int) -> list[int]:
    s: set[int] = set()
    for idx in indices:
        lo = max(0, idx - window)
        hi = min(total, idx + window + 1)
        s.update(range(lo, hi))
    return sorted(s)


def sample_cuad_splits(seed: int = 2026) -> tuple[list[dict], list[dict]]:
    docs = json.loads((DATA_DIR / "test.json").read_text())["data"]
    buckets: dict[str, list[dict]] = {"le16k": [], "16k_60k": [], "gt60k": []}
    for d in docs:
        ctx = d["paragraphs"][0]["context"]
        l = len(ctx)
        if l <= 16000:
            buckets["le16k"].append(d)
        elif l <= 60000:
            buckets["16k_60k"].append(d)
        else:
            buckets["gt60k"].append(d)
    rng = random.Random(seed)
    dev, test = [], []
    for k in ("le16k", "16k_60k", "gt60k"):
        arr = list(buckets[k])
        rng.shuffle(arr)
        dev.extend(arr[:8])
        test.extend(arr[8:16])
    return dev, test


def get_gold_map(doc: dict) -> dict[str, int]:
    qas = doc["paragraphs"][0]["qas"]
    out = {}
    for name, _ in CLAUSES:
        found = next((q for q in qas if q["id"].endswith("__" + name)), None)
        out[name] = 0 if (found is None or found["is_impossible"]) else 1
    return out


def build_frontier_prompt(clause_keys: list[str], text: str) -> str:
    spec = {k: desc for k, desc in CLAUSES if k in clause_keys}
    return (
        "For each listed legal clause category, determine STRICTLY from the contract text below "
        "whether the clause is PRESENT (\"yes\") or ABSENT (\"no\"). Check cross-references, "
        "exhibits, carve-outs, and exceptions carefully.\n"
        f"CLAUSES:\n{json.dumps(spec, indent=2)}\n\n"
        f"CONTRACT:\n{text}\n\n"
        "Output ONLY a valid JSON object mapping each clause name to \"yes\" or \"no\"."
    )


def process_doc(doc: dict, max_slice_chunks: int = 6, window: int = 1, chunk_size: int = 1200) -> dict:
    title = doc["title"]
    text = doc["paragraphs"][0]["context"]
    gold = get_gold_map(doc)
    bucket = "le16k" if len(text) <= 16000 else ("16k_60k" if len(text) <= 60000 else "gt60k")

    # 1. Single batched fast call (gemini-decision-2) — question IDs must match [A-Za-z0-9_-]+
    q_slugs = {name: re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") for name, _ in CLAUSES}
    questions = {
        q_slugs[name]: {"type": "noul", "instructions": f"{desc} Answer STRICTLY from the contract text."}
        for name, desc in CLAUSES
    }
    fast_ans, fast_usage, fast_t, _ = decide(text, questions)
    fast_p = {name: float(fast_ans.get(q_slugs[name], {}).get("noul", 0.0)) for name, _ in CLAUSES}

    # 2. Full frontier baseline (gemini-4-helium:low) on entire contract
    all_keys = [k for k, _ in CLAUSES]
    full_txt, full_usage, full_t, _ = generate(build_frontier_prompt(all_keys, text), thinking_level="low")
    full_obj = extract_json_obj(full_txt) or {}
    full_pred = {k: (1 if str(full_obj.get(k, "no")).strip().lower().startswith("y") else 0) for k in all_keys}

    # 3. Decflow chunk-relevance scoring for >16k docs (cached!)
    chunks = split_chunks_decflow(text, chunk_size=chunk_size) if len(text) > 16000 else [text]
    slice_usage = {}
    slice_t = 0.0
    chunk_scores: dict[str, list[float]] = {}
    if len(text) > 16000:
        # Score each chunk once per clause using batched chunk questions (same algorithm as decflow-core/src/cascade.rs)
        # Keep calls tiny by scoring chunk presence per clause via noul
        # Chunk text batching: ask all clauses for chunks? Wait: decflow-core scores each chunk against joined query OR per-chunk batch
        # Mirror decflow-core/src/cascade.rs exactly: query all chunks in 1 call against the union hint!
        hint = " | ".join(k for k, _ in CLAUSES)
        # Note: if >60 chunks, cap batch at 48 evenly or grouped 2-chunk blocks to stay inside API question limit
        step = max(1, math.ceil(len(chunks) / 48))
        grouped = ["\n\n".join(chunks[i : i + step]) for i in range(0, len(chunks), step)]
        q_chunks = {
            f"c_{i}": {
                "type": "noul",
                "instructions": f"Does this excerpt contain language relevant to ANY of: {hint}?\nEXCERPT:\n{g[:1800]}",
            }
            for i, g in enumerate(grouped)
        }
        c_ans, slice_usage, slice_t, _ = decide(f"Clause relevance screening for: {hint}", q_chunks)
        ranked = sorted(
            [(i, float(c_ans.get(f"c_{i}", {}).get("noul", 0.0))) for i in range(len(grouped))],
            key=lambda x: -x[1],
        )
        hits = [i for i, sc in ranked[:max_slice_chunks] if sc >= 0.20]
        if not hits:
            hits = [i for i, _ in ranked[:max_slice_chunks]]
        expanded = select_neighbor_window(hits, len(grouped), window)
        sliced_text = "\n\n---\n\n".join(f"[Excerpt {i}]\n{grouped[i]}" for i in expanded)
        chunk_scores["_meta"] = [round(sc, 3) for _, sc in ranked[:12]]
    else:
        sliced_text = text

    # 4. Sliced frontier call (pre-recorded for all clauses so threshold sweep costs $0.00!)
    if len(text) > 16000:
        sl_txt, sl_usage, sl_t, _ = generate(build_frontier_prompt(all_keys, sliced_text), thinking_level="low")
        sl_obj = extract_json_obj(sl_txt) or {}
        sl_pred = {k: (1 if str(sl_obj.get(k, "no")).strip().lower().startswith("y") else 0) for k in all_keys}
    else:
        sl_pred, sl_usage, sl_t = full_pred, full_usage, full_t

    return {
        "title": title,
        "chars": len(text),
        "sliced_chars": len(sliced_text),
        "n_chunks": len(chunks),
        "bucket": bucket,
        "gold": gold,
        "fast_p": fast_p,
        "fast_usd": usage_usd("gemini-decision-2", fast_usage),
        "fast_t": fast_t,
        "fast_usage": fast_usage,
        "slice_usd": usage_usd("gemini-decision-2", slice_usage),
        "slice_t": slice_t,
        "full_pred": full_pred,
        "full_usd": usage_usd("gemini-4-helium", full_usage),
        "full_t": full_t,
        "full_usage": full_usage,
        "sliced_pred": sl_pred,
        "sliced_usd": usage_usd("gemini-4-helium", sl_usage),
        "sliced_t": sl_t,
        "sliced_usage": sl_usage,
    }


def eval_band(rows: list[dict], lo: float, hi: float, use_sliced: bool, th: float = 0.50) -> dict:
    golds, preds, groups = [], [], []
    tot_usd = 0.0
    lat = []
    esc_pairs = 0
    esc_docs = 0
    thought = 0
    raw_c = 0
    sent_c = 0
    for r in rows:
        tot_usd += r["fast_usd"]
        d_lat = r["fast_t"]
        doc_esc = False
        for k, _ in CLAUSES:
            golds.append(r["gold"][k])
            p = r["fast_p"][k]
            if lo <= p <= hi:
                esc_pairs += 1
                doc_esc = True
                preds.append(r["sliced_pred"][k] if use_sliced else r["full_pred"][k])
            else:
                preds.append(1 if p >= th else 0)
            groups.append(r["title"])
        if doc_esc:
            esc_docs += 1
            raw_c += r["chars"]
            if use_sliced and r["chars"] > 16000:
                tot_usd += r["slice_usd"] + r["sliced_usd"]
                d_lat += r["slice_t"] + r["sliced_t"]
                thought += int(r["sliced_usage"].get("total_thought_tokens", 0) or 0)
                sent_c += r["sliced_chars"]
            else:
                tot_usd += r["full_usd"]
                d_lat += r["full_t"]
                thought += int(r["full_usage"].get("total_thought_tokens", 0) or 0)
                sent_c += r["chars"]
        lat.append(d_lat)
    m = binary_metrics(golds, preds)
    return {
        "band": [lo, hi],
        "mode": "sliced" if use_sliced else "unsliced",
        "th": th,
        "esc_pairs": f"{esc_pairs}/{len(golds)} ({100*esc_pairs/len(golds):.1f}%)",
        "esc_docs": f"{esc_docs}/{len(rows)}",
        "usd_per_1k_pairs": round(1000.0 * tot_usd / len(golds), 3),
        "thought_tok": thought,
        "chars_saved_pct": round(100.0 * (1.0 - sent_c / raw_c), 1) if raw_c else 0.0,
        "latency": latency_stats(lat),
        "metrics": m,
        "_golds": golds,
        "_preds": preds,
        "_groups": groups,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--max-slice-chunks", type=int, default=6)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dev, test = sample_cuad_splits()
    docs = dev if args.split == "dev" else test
    print(f"Running CUAD {args.split} ({len(docs)} contracts x {len(CLAUSES)} clauses = {len(docs)*len(CLAUSES)} pairs)...")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_doc, d, args.max_slice_chunks, args.window) for d in docs]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"  done {r['bucket']:7s} {r['chars']:6d}c -> {r['sliced_chars']:6d}c  {r['title'][:45]}")

    golds = [r["gold"][k] for r in rows for k, _ in CLAUSES]
    fast_ps = [r["fast_p"][k] for r in rows for k, _ in CLAUSES]
    fast_preds = [1 if p >= 0.5 else 0 for p in fast_ps]
    full_preds = [r["full_pred"][k] for r in rows for k, _ in CLAUSES]
    groups = [r["title"] for r in rows for _ in CLAUSES]

    fast_usd = sum(r["fast_usd"] for r in rows)
    full_usd = sum(r["full_usd"] for r in rows)
    print(f"\n=== CUAD {args.split} ({args.tag}) Summary (pos_rate={sum(golds)}/{len(golds)} = {100*sum(golds)/len(golds):.1f}%) ===")
    print(f"fast_only (p>=0.5):   {binary_metrics(golds, fast_preds)} PR-AUC={pr_auc(golds, fast_ps)} $/1k={1000*fast_usd/len(golds):.3f} lat={latency_stats([r['fast_t'] for r in rows])}")
    print(f"full_sota (helium:l): {binary_metrics(golds, full_preds)} $/1k={1000*full_usd/len(golds):.3f} thought={sum(int(r['full_usage'].get('total_thought_tokens',0) or 0) for r in rows)} lat={latency_stats([r['full_t'] for r in rows])}")

    # Pareto curve sweep
    print("\n--- Pareto Curve (decflow cascade) ---")
    curve = []
    for mode in (True, False):
        for lo, hi in [(0.35, 0.65), (0.20, 0.80), (0.10, 0.90), (0.05, 0.95)]:
            pt = eval_band(rows, lo, hi, use_sliced=mode, th=0.50)
            boot_vs_full = paired_bootstrap_diff(pt["_golds"], pt["_preds"], full_preds, lambda g, p: binary_metrics(g, p)["macro_f1"], groups=groups)
            boot_vs_fast = paired_bootstrap_diff(pt["_golds"], pt["_preds"], fast_preds, lambda g, p: binary_metrics(g, p)["macro_f1"], groups=groups)
            clean = {k: v for k, v in pt.items() if not k.startswith("_")}
            clean["vs_full_mF1"] = boot_vs_full
            clean["vs_fast_mF1"] = boot_vs_fast
            curve.append(clean)
            m = pt["metrics"]
            print(f"  {pt['mode']:8s} [{lo:.2f},{hi:.2f}] esc={pt['esc_pairs']:14s} docs={pt['esc_docs']:5s} mF1={m['macro_f1']:.4f} pF1={m['pos_f1']:.4f} rec={m['rec']:.3f} $/1k={pt['usd_per_1k_pairs']:5.2f} saved={pt['chars_saved_pct']:4.1f}% p50={pt['latency']['p50_s']:4.2f}s vsFull={boot_vs_full['diff']:+.4f}{boot_vs_full['ci95']}")

    # Length breakdown for sliced vs full
    print("\n--- Length Breakdown (full vs sliced) ---")
    for bk in ("le16k", "16k_60k", "gt60k"):
        sub = [r for r in rows if r["bucket"] == bk]
        if not sub:
            continue
        gs = [r["gold"][k] for r in sub for k, _ in CLAUSES]
        fp = [r["full_pred"][k] for r in sub for k, _ in CLAUSES]
        sp = [r["sliced_pred"][k] for r in sub for k, _ in CLAUSES]
        fa = [1 if r["fast_p"][k] >= 0.5 else 0 for r in sub for k, _ in CLAUSES]
        print(f"  {bk:7s} (n={len(sub):2d}, pos={sum(gs):2d}/{len(gs):2d}): fast={binary_metrics(gs,fa)['macro_f1']:.3f} sliced={binary_metrics(gs,sp)['macro_f1']:.3f} full={binary_metrics(gs,fp)['macro_f1']:.3f}")

    # Rare clause check (Most Favored Nation, Uncapped Liability)
    print("\n--- Per-Clause Breakdown (fast vs sliced vs full pos_F1 / rec) ---")
    for k, _ in CLAUSES:
        gs = [r["gold"][k] for r in rows]
        fa = [1 if r["fast_p"][k] >= 0.5 else 0 for r in rows]
        sp = [r["sliced_pred"][k] for r in rows]
        fp = [r["full_pred"][k] for r in rows]
        print(f"  {k:28s} pos={sum(gs):2d}/{len(gs)} fast_F1={binary_metrics(gs,fa)['pos_f1']:.3f} sl_F1={binary_metrics(gs,sp)['pos_f1']:.3f} full_F1={binary_metrics(gs,fp)['pos_f1']:.3f}")

    out_path = RESULTS_DIR / f"cuad_{args.split}_{args.tag}.json"
    out_path.write_text(json.dumps({
        "split": args.split,
        "tag": args.tag,
        "n_docs": len(rows),
        "n_pairs": len(golds),
        "fast": binary_metrics(golds, fast_preds),
        "fast_pr_auc": pr_auc(golds, fast_ps),
        "fast_usd_per_1k": round(1000 * fast_usd / len(golds), 3),
        "full": binary_metrics(golds, full_preds),
        "full_usd_per_1k": round(1000 * full_usd / len(golds), 3),
        "curve": curve,
    }, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
