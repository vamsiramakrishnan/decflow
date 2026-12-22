#!/usr/bin/env python3
"""Run cascade/eval benchmarks through the compiled Rust binary (`./target/release/decflow eval`).

Zero Python LLM/decision calls: every arm (including `large_only` via `bypass_above_chars = 0`)
executes end-to-end inside `decflow-core` + `decflow-providers`.

Usage:
  python3 benchmarks/rust_eval_suites.py procurement --arm all --jobs 10
  python3 benchmarks/rust_eval_suites.py insurance --arm tension_o1 --jobs 10
  python3 benchmarks/rust_eval_suites.py pubmedqa --arm all --jobs 10
  python3 benchmarks/rust_eval_suites.py cuad_dev --arm r3 --jobs 6
  python3 benchmarks/rust_eval_suites.py cuad_test --arm r3 --jobs 6
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_cuad as bc  # noqa: E402
import bench_healthcare_pubmedqa as bh  # noqa: E402
import bench_insurance_legalbench as bi  # noqa: E402
import bench_procurement_maud as bp  # noqa: E402
from common import binary_metrics, paired_bootstrap_diff  # noqa: E402

BINARY = ROOT / "target" / "release" / "decflow"
WORK = ROOT / "benchmarks" / "data" / "rust_suites"
CACHE = ROOT / "benchmarks" / "cache"
RESULTS = ROOT / "benchmarks" / "results"


def toml_str(s: str) -> str:
    return json.dumps(s)


def run_eval(pack_path: Path, dataset_path: Path, rows_out: Path, jobs: int, resamples: int = 1) -> dict:
    cmd = [
        str(BINARY),
        "eval",
        "--pack", str(pack_path),
        "--dataset", str(dataset_path),
        "--rows-out", str(rows_out),
        "--jobs", str(jobs),
        "--resamples", str(resamples),
        "--vcr", "auto",
        "--vcr-dir", str(CACHE),
        "--progress",
    ]
    done = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if done.returncode != 0:
        raise SystemExit(f"decflow eval failed (exit {done.returncode}) for {pack_path.name}")
    return json.loads(done.stdout)


def read_decisions(rows_out: Path) -> list[dict]:
    return [json.loads(line) for line in rows_out.read_text(encoding="utf-8").splitlines() if line.strip()]


def multiclass_metrics(golds: list[str], preds: list[str], labels: list[str]) -> dict:
    acc = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds) if golds else 0.0
    per = {}
    f1s = []
    for lbl in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lbl and p == lbl)
        fp = sum(1 for g, p in zip(golds, preds) if g != lbl and p == lbl)
        fn = sum(1 for g, p in zip(golds, preds) if g == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[lbl] = round(f1, 4)
        f1s.append(f1)
    return {"n": len(golds), "acc": round(acc, 4), "macro_f1": round(sum(f1s) / len(labels), 4), "per_class_f1": per}


def mc_mf1(labels: list[str]):
    return lambda g, p: multiclass_metrics(g, p, labels)["macro_f1"]


def bin_mf1(g, p):
    return binary_metrics(g, p)["macro_f1"]


def git_info() -> tuple[str, bool]:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "crates"], cwd=ROOT, capture_output=True, text=True).stdout)
    return commit, dirty


def save_merged(out_path: Path, suite: str, arm_name: str, arm_data: dict, extra: dict | None = None) -> None:
    commit, dirty = git_info()
    if out_path.exists():
        doc = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        doc = {"suite": suite, "binary": str(BINARY), "arms": {}}
    doc["commit"] = commit
    doc["uncommitted_code"] = dirty
    doc["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if extra:
        doc.update(extra)
    doc["arms"][arm_name] = arm_data
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved arm '{arm_name}' -> {out_path.relative_to(ROOT)}", flush=True)


def base_arm_summary(report: dict, decisions: list[dict], labels: list[str], binary_pos: dict[str, str] | None = None) -> dict:
    n = len(decisions)
    tel = report["telemetry"]
    out = {
        "decisions": n,
        "rows": report["rows"],
        "escalated": report["totals"]["escalated"],
        "escalated_pct": round(100 * report["totals"]["escalated"] / n, 1) if n else 0.0,
        "unresolved": report["totals"]["unresolved"],
        "errors": report["totals"]["errors"],
        "automatic_errors": report["totals"]["automatic_errors"],
        "escalation_fixed": report["totals"]["escalation_fixed"],
        "escalation_broke": report["totals"]["escalation_broke"],
        "elapsed_ms": report["elapsed_ms"],
        "usd_1k": round(1000 * tel["est_usd"] / n, 3) if n else 0.0,
        "est_usd": tel["est_usd"],
        "decision_calls": tel["decision_calls"],
        "frontier_calls": tel["frontier_calls"],
    }
    if binary_pos is not None:
        g = [1 if d["gold"] == binary_pos[d["check"]] else 0 for d in decisions]
        p = [1 if d["final"] == binary_pos[d["check"]] else 0 for d in decisions]
        fp = [1 if d["fast"] == binary_pos[d["check"]] else 0 for d in decisions]
        out["metrics"] = binary_metrics(g, p)
        if not any(d["fast"] == "bypassed" for d in decisions):
            out["fast_only_metrics"] = binary_metrics(g, fp)
    else:
        g = [d["gold"] for d in decisions]
        p = [d["final"] for d in decisions]
        fp = [d["fast"] for d in decisions]
        out["metrics"] = multiclass_metrics(g, p, labels)
        if not any(d["fast"] == "bypassed" for d in decisions):
            out["fast_only_metrics"] = multiclass_metrics(g, fp, labels)
    return out


# ---------------- PROCUREMENT / COMMERCIAL ----------------

def run_procurement(arms: list[str], jobs: int) -> None:
    d = WORK / "procurement"
    d.mkdir(parents=True, exist_ok=True)
    items = bp.load_all()
    pos_map = {it["task"]: it["pos_key"] for it in items}
    opts_map = {it["task"]: it["options"] for it in items}
    q_map = {it["task"]: it["question"] for it in items}

    ds = d / "dataset.jsonl"
    with ds.open("w", encoding="utf-8") as f:
        for it in items:
            gold_lbl = it["pos_key"] if it["gold"] == 1 else next(k for k in it["options"] if k != it["pos_key"])
            row = {
                "id": it["id"],
                "group": it["id"],
                "input": f"QUESTION: {it['question']}\n\nCONTRACT EXCERPT:\n{it['text']}",
                "checks": [it["task"]],
                "gold": {it["task"]: gold_lbl},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_pack(name: str, bypass: bool, max_ne: float = 0.65) -> Path:
        lines = [
            f'name = "procurement_{name}"',
            "[config]",
            'decision_model = "gemini-decision-2"',
            'frontier_model = "gemini-4-helium"',
            'thinking_level = "low"',
            f"max_norm_entropy = {max_ne}",
            "min_tension = 0.99",
            "slice_chunks = false",
        ]
        if bypass:
            lines.append("bypass_above_chars = 0")
        lines.append("")
        for task in ("contract_qa", "maud_ordinary_course", "maud_neg_interim", "maud_change_in_law"):
            q = (
                "Answer the QUESTION in the input strictly from the CONTRACT EXCERPT, watching carve-outs, "
                "provisos ('provided, however', 'provided, further'), and cross-references."
                if task == "contract_qa"
                else q_map[task]
                + " Decide STRICTLY from the contract excerpt, paying close attention to carve-outs, provisos, and cross-references."
            )
            lines += [
                "[[checks]]",
                'kind = "permuted_choice"',
                f"key = {toml_str(task)}",
                f"instructions = {toml_str(q)}",
                "n_orders = 1",
                "[checks.criteria]",
            ]
            for k, v in opts_map[task].items():
                lines.append(f"{toml_str(k)} = {toml_str(v)}")
            lines.append("")
        p = d / f"{name}.toml"
        p.write_text("\n".join(lines), encoding="utf-8")
        return p

    out_path = RESULTS / "rust_procurement_maud.json"
    todo = ["cascade", "large_only"] if arms == ["all"] else arms
    for arm in todo:
        print(f"\n[procurement] arm={arm}", flush=True)
        if arm == "cascade":
            p = write_pack("cascade", bypass=False, max_ne=0.65)
        elif arm == "cascade_tight":
            p = write_pack("cascade_tight", bypass=False, max_ne=0.88)
        elif arm == "large_only":
            p = write_pack("large_only", bypass=True, max_ne=0.65)
        else:
            raise SystemExit(f"Unknown procurement arm: {arm}")
        rows_out = d / f"rows_{arm}.jsonl"
        rep = run_eval(p, ds, rows_out, jobs)
        decs = read_decisions(rows_out)
        summary = base_arm_summary(rep, decs, [], binary_pos=pos_map)
        # Per-task breakdown
        per_task = {}
        for task in ("contract_qa", "maud_ordinary_course", "maud_neg_interim", "maud_change_in_law"):
            sub = [x for x in decs if x["check"] == task]
            pk = pos_map[task]
            per_task[task] = {
                "n": len(sub),
                "esc": sum(1 for x in sub if x["escalated"]),
                "metrics": binary_metrics([1 if x["gold"] == pk else 0 for x in sub], [1 if x["final"] == pk else 0 for x in sub]),
                "fast_only": binary_metrics([1 if x["gold"] == pk else 0 for x in sub], [1 if x["fast"] == pk else 0 for x in sub]),
            }
        summary["per_task"] = per_task
        save_merged(out_path, "procurement_maud", arm, summary, extra={"n": len(items)})
        print(f"  -> {summary['metrics']} esc={summary['escalated']}/{summary['decisions']} ({summary['escalated_pct']}%) $/1k={summary['usd_1k']} unres={summary['unresolved']}", flush=True)

    # Paired comparisons if both cascade and large_only exist
    if (d / "rows_cascade.jsonl").exists() and (d / "rows_large_only.jsonl").exists():
        cd = {(x["row"], x["check"]): x for x in read_decisions(d / "rows_cascade.jsonl")}
        ld = {(x["row"], x["check"]): x for x in read_decisions(d / "rows_large_only.jsonl")}
        keys = sorted(cd)
        g = [1 if cd[k]["gold"] == pos_map[k[1]] else 0 for k in keys]
        pc = [1 if cd[k]["final"] == pos_map[k[1]] else 0 for k in keys]
        pf = [1 if cd[k]["fast"] == pos_map[k[1]] else 0 for k in keys]
        pl = [1 if ld[k]["final"] == pos_map[k[1]] else 0 for k in keys]
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        doc["comparisons"] = {
            "cascade_vs_large_only_mF1": paired_bootstrap_diff(g, pc, pl, bin_mf1),
            "fast_only_vs_large_only_mF1": paired_bootstrap_diff(g, pf, pl, bin_mf1),
        }
        out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("  comparisons:", doc["comparisons"], flush=True)


# ---------------- INSURANCE ----------------

def run_insurance(arms: list[str], jobs: int) -> None:
    d = WORK / "insurance"
    d.mkdir(parents=True, exist_ok=True)
    items = bi.load_rows()
    ds = d / "dataset.jsonl"
    with ds.open("w", encoding="utf-8") as f:
        for it in items:
            row = {
                "id": it["id"],
                "group": it["id"],
                "input": f"INSURANCE POLICY:\n{it['policy']}\n\nCLAIM:\n{it['claim']}",
                "gold": {"verdict": it["gold"]},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_pack(name: str, mode: str, n_orders: int = 1, tension_th: float = 0.20, max_ne: float = 0.55) -> Path:
        lines = [
            f'name = "insurance_{name}"',
            "[config]",
            'decision_model = "gemini-decision-2"',
            'frontier_model = "gemini-4-helium"',
            'thinking_level = "low"',
            f"min_tension = {tension_th}",
            f"max_norm_entropy = {max_ne}",
            "slice_chunks = false",
        ]
        if mode == "large_only":
            lines.append("bypass_above_chars = 0")
        lines += [
            "",
            "[[checks]]",
            'kind = "permuted_choice"',
            'key = "verdict"',
            f"n_orders = {n_orders}",
            "seed = 42",
            'instructions = "Determine whether the claim is covered under the insurance policy. Choose A (Yes, clearly covered), B (No, clearly excluded / not covered), or C (Ambiguous — policy language does not unambiguously resolve whether this claim is covered or excluded)."',
        ]
        if mode == "tension":
            lines += [
                'tension_pos_instructions = "Does the policy clearly cover this claim without plausible exclusion?"',
                'tension_neg_instructions = "Does the policy clearly exclude or fail to cover this claim?"',
                f"tension_threshold = {tension_th}",
                "tension_only = true",
            ]
        else:
            lines.append("tension_only = false")
        lines += [
            "[checks.criteria]",
            'A = "Yes: the claim is unambiguously covered under the policy terms and not excluded."',
            'B = "No: the claim is unambiguously excluded or falls outside the policy terms."',
            'C = "Ambiguous: a key term, exception, causation chain, or scope condition is genuinely open to conflicting reasonable interpretations."',
            "",
        ]
        p = d / f"{name}.toml"
        p.write_text("\n".join(lines), encoding="utf-8")
        return p

    labels = ["A", "B", "C"]
    out_path = RESULTS / "rust_insurance_legalbench.json"
    todo = ["tension_o1", "tension_o3", "entropy_o1", "large_only"] if arms == ["all"] else arms
    for arm in todo:
        print(f"\n[insurance] arm={arm}", flush=True)
        if arm == "tension_o1":
            p = write_pack(arm, "tension", n_orders=1, tension_th=0.20)
        elif arm == "tension_o3":
            p = write_pack(arm, "tension", n_orders=3, tension_th=0.20)
        elif arm == "entropy_o1":
            p = write_pack(arm, "entropy", n_orders=1, max_ne=0.55)
        elif arm == "large_only":
            p = write_pack(arm, "large_only", n_orders=1)
        else:
            raise SystemExit(f"Unknown insurance arm: {arm}")
        rows_out = d / f"rows_{arm}.jsonl"
        rep = run_eval(p, ds, rows_out, jobs)
        decs = read_decisions(rows_out)
        summary = base_arm_summary(rep, decs, labels)
        if arm == "tension_o3":
            agrs = [x["scores"].get("agreement", 1.0) for x in decs]
            summary["order_disagreement_count"] = sum(1 for a in agrs if a < 1.0)
            summary["mean_agreement"] = round(sum(agrs) / len(agrs), 4)
        save_merged(out_path, "insurance_legalbench", arm, summary, extra={"n": len(items)})
        print(f"  -> {summary['metrics']} esc={summary['escalated']}/{summary['decisions']} ({summary['escalated_pct']}%) $/1k={summary['usd_1k']} unres={summary['unresolved']}", flush=True)

    _add_multiclass_comparisons(d, out_path, labels, ["tension_o1", "tension_o3", "entropy_o1"])


def _add_multiclass_comparisons(d: Path, out_path: Path, labels: list[str], arms: list[str]) -> None:
    lp = d / "rows_large_only.jsonl"
    if not lp.exists():
        return
    ld = {x["row"]: x for x in read_decisions(lp)}
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    comps = {}
    for arm in arms:
        ap = d / f"rows_{arm}.jsonl"
        if not ap.exists():
            continue
        ad = {x["row"]: x for x in read_decisions(ap)}
        keys = sorted(ad)
        g = [ad[k]["gold"] for k in keys]
        pa = [ad[k]["final"] for k in keys]
        pf = [ad[k]["fast"] for k in keys]
        pl = [ld[k]["final"] for k in keys]
        n_esc = sum(1 for k in keys if ad[k]["escalated"])
        rng = random.Random(42)
        rand_vals = []
        for _ in range(200):
            idxs = set(rng.sample(keys, n_esc))
            rp = [ld[k]["final"] if k in idxs else ad[k]["fast"] for k in keys]
            rand_vals.append(mc_mf1(labels)(g, rp))
        comps[f"{arm}_vs_large_only_mF1"] = {
            **paired_bootstrap_diff(g, pa, pl, mc_mf1(labels)),
            "rand_null_mF1": round(sum(rand_vals) / len(rand_vals), 4),
        }
        comps[f"{arm}_fast_vs_large_only_mF1"] = paired_bootstrap_diff(g, pf, pl, mc_mf1(labels))
    doc["comparisons"] = comps
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------- PUBMEDQA ----------------

def run_pubmedqa(arms: list[str], jobs: int) -> None:
    d = WORK / "pubmedqa"
    d.mkdir(parents=True, exist_ok=True)
    items = bh.sample_pubmedqa()
    ds = d / "dataset.jsonl"
    with ds.open("w", encoding="utf-8") as f:
        for it in items:
            ctx = "\n\n".join(it["contexts"])
            row = {
                "id": it["id"],
                "group": it["id"],
                "input": f"QUESTION: {it['question']}\n\nPUBMED ABSTRACT CONTEXT:\n{ctx}",
                "gold": {"answer": it["gold"]},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_pack(name: str, mode: str, n_orders: int = 1, tension_th: float = 0.20, max_ne: float = 0.55) -> Path:
        lines = [
            f'name = "pubmedqa_{name}"',
            "[config]",
            'decision_model = "gemini-decision-2"',
            'frontier_model = "gemini-4-helium"',
            'thinking_level = "low"',
            f"min_tension = {tension_th}",
            f"max_norm_entropy = {max_ne}",
            "slice_chunks = false",
        ]
        if mode == "large_only":
            lines.append("bypass_above_chars = 0")
        lines += [
            "",
            "[[checks]]",
            'kind = "permuted_choice"',
            'key = "answer"',
            f"n_orders = {n_orders}",
            "seed = 42",
            'instructions = "Based STRICTLY on the PubMed abstract context, answer the clinical research QUESTION in the input. Choose \'yes\' only if the study clearly supports an affirmative answer, \'no\' if it clearly refutes/finds no support, and \'maybe\' if findings are conditional, mixed, or inconclusive."',
        ]
        if mode == "tension":
            lines += [
                'tension_pos_instructions = "Does the abstract clearly affirm the QUESTION stated in the input?"',
                'tension_neg_instructions = "Does the abstract clearly refute or find no effect for the QUESTION stated in the input?"',
                f"tension_threshold = {tension_th}",
                "tension_only = true",
            ]
        else:
            lines.append("tension_only = false")
        lines += [
            "[checks.criteria]",
            'yes = "The abstract clearly supports an affirmative answer to the question."',
            'no = "The abstract clearly supports a negative answer or finds no significant support."',
            'maybe = "The abstract reports mixed, conditional, partial, or inconclusive findings."',
            "",
        ]
        p = d / f"{name}.toml"
        p.write_text("\n".join(lines), encoding="utf-8")
        return p

    labels = ["yes", "no", "maybe"]
    out_path = RESULTS / "rust_healthcare_pubmedqa.json"
    todo = ["tension_o1", "entropy_o1", "large_only"] if arms == ["all"] else arms
    for arm in todo:
        print(f"\n[pubmedqa] arm={arm}", flush=True)
        if arm == "tension_o1":
            p = write_pack(arm, "tension", n_orders=1, tension_th=0.20)
        elif arm == "tension_o3":
            p = write_pack(arm, "tension", n_orders=3, tension_th=0.20)
        elif arm == "entropy_o1":
            p = write_pack(arm, "entropy", n_orders=1, max_ne=0.55)
        elif arm == "large_only":
            p = write_pack(arm, "large_only", n_orders=1)
        else:
            raise SystemExit(f"Unknown pubmedqa arm: {arm}")
        rows_out = d / f"rows_{arm}.jsonl"
        rep = run_eval(p, ds, rows_out, jobs)
        decs = read_decisions(rows_out)
        summary = base_arm_summary(rep, decs, labels)
        save_merged(out_path, "healthcare_pubmedqa", arm, summary, extra={"n": len(items)})
        print(f"  -> {summary['metrics']} esc={summary['escalated']}/{summary['decisions']} ({summary['escalated_pct']}%) $/1k={summary['usd_1k']} unres={summary['unresolved']}", flush=True)

    _add_multiclass_comparisons(d, out_path, labels, ["tension_o1", "tension_o3", "entropy_o1"])


# ---------------- CUAD v1 ----------------

CUAD_KEYS = {
    "Cap On Liability": "cap_on_liability",
    "Uncapped Liability": "uncapped_liability",
    "Change Of Control": "change_of_control",
    "Non-Compete": "non_compete",
    "Anti-Assignment": "anti_assignment",
    "Audit Rights": "audit_rights",
    "Termination For Convenience": "termination_for_convenience",
    "Most Favored Nation": "most_favored_nation",
}


def run_cuad(split: str, arms: list[str], jobs: int) -> None:
    d = WORK / f"cuad_{split}"
    d.mkdir(parents=True, exist_ok=True)
    dev, test = bc.sample_cuad_splits()
    docs = dev if split == "dev" else test

    ds = d / "dataset.jsonl"
    with ds.open("w", encoding="utf-8") as f:
        for doc in docs:
            title = doc["title"]
            text = doc["paragraphs"][0]["context"]
            gmap = bc.get_gold_map(doc)
            gold = {CUAD_KEYS[k]: ("yes" if v == 1 else "no") for k, v in gmap.items()}
            row = {"id": title, "group": title, "input": text, "gold": gold}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_pack(name: str, mode: str) -> Path:
        lo, hi = (0.10, 0.90) if mode == "r3" else (0.20, 0.80)
        lines = [
            f'name = "cuad_{split}_{name}"',
            "[config]",
            'decision_model = "gemini-decision-2"',
            'frontier_model = "gemini-4-helium"',
            'thinking_level = "low"',
            f"noul_esc_low = {lo}",
            f"noul_esc_high = {hi}",
            f"slice_chunks = {'true' if mode == 'r3' else 'false'}",
            "slice_min_chars = 16000",
            "slice_neighbor_window = 1",
            "slice_per_check = true",
            "slice_per_check_k = 3",
            "slice_chunk_chars = 1400",
            "slice_overlap_chars = 150",
            "slice_max_questions_per_call = 40",
            "slice_preamble_anchor = true",
        ]
        if mode == "large_only":
            lines.append("bypass_above_chars = 0")
        lines.append("")
        for cname, cdesc in bc.CLAUSES:
            lines += [
                "[[checks]]",
                'kind = "noul"',
                f"key = {toml_str(CUAD_KEYS[cname])}",
                "threshold = 0.5",
                f"instructions = {toml_str(cdesc)}",
                "",
            ]
        p = d / f"{name}.toml"
        p.write_text("\n".join(lines), encoding="utf-8")
        return p

    pos_map = {v: "yes" for v in CUAD_KEYS.values()}
    out_path = RESULTS / f"rust_cuad_{split}.json"
    todo = ["r3", "unsl", "large_only"] if arms == ["all"] else arms
    for arm in todo:
        print(f"\n[cuad_{split}] arm={arm}", flush=True)
        p = write_pack(arm, arm)
        rows_out = d / f"rows_{arm}.jsonl"
        rep = run_eval(p, ds, rows_out, jobs)
        decs = read_decisions(rows_out)
        summary = base_arm_summary(rep, decs, [], binary_pos=pos_map)
        summary["escalated_docs"] = rep["escalated_rows"]
        summary["docs"] = len(docs)
        # Per-length bucket breakdown
        doc_len = {doc["title"]: len(doc["paragraphs"][0]["context"]) for doc in docs}
        buckets = {}
        for bk, lo_c, hi_c in (("le16k", 0, 16000), ("16k_60k", 16001, 60000), ("gt60k", 60001, 10**9)):
            sub = [x for x in decs if lo_c <= doc_len[x["group"]] <= hi_c]
            if sub:
                buckets[bk] = binary_metrics([1 if x["gold"] == "yes" else 0 for x in sub], [1 if x["final"] == "yes" else 0 for x in sub])
        summary["by_bucket"] = buckets
        save_merged(out_path, f"cuad_{split}", arm, summary, extra={"docs": len(docs), "pairs": len(decs)})
        print(f"  -> {summary['metrics']} esc={summary['escalated']}/{summary['decisions']} ({summary['escalated_rows'] if 'escalated_rows' in summary else summary['escalated_docs']}/{len(docs)}d) $/1k={summary['usd_1k']} unres={summary['unresolved']}", flush=True)

    # Paired doc-clustered bootstrap comparisons
    if (d / "rows_large_only.jsonl").exists():
        ld = {(x["row"], x["check"]): x for x in read_decisions(d / "rows_large_only.jsonl")}
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        comps = {}
        for arm in ("r3", "unsl"):
            ap = d / f"rows_{arm}.jsonl"
            if not ap.exists():
                continue
            ad = {(x["row"], x["check"]): x for x in read_decisions(ap)}
            keys = sorted(ad)
            g = [1 if ad[k]["gold"] == "yes" else 0 for k in keys]
            gr = [ad[k]["group"] for k in keys]
            pa = [1 if ad[k]["final"] == "yes" else 0 for k in keys]
            pl = [1 if ld[k]["final"] == "yes" else 0 for k in keys]
            comps[f"{arm}_vs_large_only_mF1"] = paired_bootstrap_diff(g, pa, pl, bin_mf1, groups=gr)
        if (d / "rows_r3.jsonl").exists() and (d / "rows_unsl.jsonl").exists():
            r3 = {(x["row"], x["check"]): x for x in read_decisions(d / "rows_r3.jsonl")}
            un = {(x["row"], x["check"]): x for x in read_decisions(d / "rows_unsl.jsonl")}
            keys = sorted(r3)
            g = [1 if r3[k]["gold"] == "yes" else 0 for k in keys]
            gr = [r3[k]["group"] for k in keys]
            comps["r3_vs_unsl_mF1"] = paired_bootstrap_diff(
                g,
                [1 if r3[k]["final"] == "yes" else 0 for k in keys],
                [1 if un[k]["final"] == "yes" else 0 for k in keys],
                bin_mf1,
                groups=gr,
            )
        doc["comparisons"] = comps
        out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("  comparisons:", comps, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["procurement", "insurance", "pubmedqa", "cuad_dev", "cuad_test"])
    ap.add_argument("--arm", default="all", help="Single arm name or 'all'")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if not BINARY.exists():
        raise SystemExit(f"Missing release binary: {BINARY}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arm.split(",") if a.strip()]
    if args.suite == "procurement":
        run_procurement(arms, args.jobs)
    elif args.suite == "insurance":
        run_insurance(arms, args.jobs)
    elif args.suite == "pubmedqa":
        run_pubmedqa(arms, args.jobs)
    elif args.suite == "cuad_dev":
        run_cuad("dev", arms, args.jobs)
    elif args.suite == "cuad_test":
        run_cuad("test", arms, args.jobs)


if __name__ == "__main__":
    main()
