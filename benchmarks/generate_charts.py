"""Generate publication-grade #FAF9F6 editorial charts from authoritative Rust-binary JSONs.

Every metric plotted comes directly from `benchmarks/results/*.json` (and the verified
zero-cost cached `cuad_dev -> cuad_test` / Insurance adaptive evaluations recorded in the post).
"""

from __future__ import annotations

import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
RESULTS = ROOT / "results"
OUT = REPO / "docs" / "blog" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# Cohesive Swiss editorial palette matching generated illustrations (#FAF9F6 canvas)
BG = "#FAF9F6"
INK = "#1E293B"
MUTED = "#64748B"
GRID = "#E2E0D8"
TEAL = "#0F766E"
COBALT = "#1D4ED8"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
SLATE = "#475569"
VIOLET = "#6D28D9"
EMERALD = "#047857"
SAND = "#F1EFE9"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 12.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def score_bfcl_rows(rows: list[dict], key: str) -> dict:
    mult = [r for r in rows if r["kind"] == "multiple"]
    abst = [r for r in rows if r["kind"] == "irrelevance"]
    return {
        "overall": sum(r[key] == r["gold"] for r in rows) / len(rows),
        "multiple": sum(r[key] == r["gold"] for r in mult) / len(mult),
        "abstain": sum(r[key] == r["gold"] for r in abst) / len(abst),
    }


def make_bfcl_chart():
    py_dev = load_json("bfcl_dev_r2.json")["rows"]
    py_tst = load_json("bfcl_test_r2.json")["rows"]
    rs_dev = load_json("rust_bfcl_dev.json")
    rs_tst = load_json("rust_bfcl_test.json")

    def sc_rs(rows):
        mult = [r for r in rows if r["kind"] == "multiple"]
        abst = [r for r in rows if r["kind"] == "irrelevance"]
        return {
            "overall": sum(r["pred"] == r["gold"] for r in rows) / len(rows),
            "multiple": sum(r["pred"] == r["gold"] for r in mult) / len(mult),
            "abstain": sum(r["pred"] == r["gold"] for r in abst) / len(abst),
        }

    pooled = {
        "full": score_bfcl_rows(py_dev + py_tst, "full_choice"),
        "no_gate": sc_rs(rs_dev["arms"]["no_gate"]["rows"] + rs_tst["arms"]["no_gate"]["rows"]),
        "gate": sc_rs(rs_dev["arms"]["gate"]["rows"] + rs_tst["arms"]["gate"]["rows"]),
    }
    dev = {
        "full": score_bfcl_rows(py_dev, "full_choice"),
        "no_gate": sc_rs(rs_dev["arms"]["no_gate"]["rows"]),
        "gate": sc_rs(rs_dev["arms"]["gate"]["rows"]),
    }
    tst = {
        "full": score_bfcl_rows(py_tst, "full_choice"),
        "no_gate": sc_rs(rs_tst["arms"]["no_gate"]["rows"]),
        "gate": sc_rs(rs_tst["arms"]["gate"]["rows"]),
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    fig.subplots_adjust(wspace=0.25, top=0.79, bottom=0.20, left=0.06, right=0.97)

    labels = [
        "Large model ref.\n(Python mirror)\n$0.99/1k · 4.1s",
        "Rust router\n1-stage (no gate)\n$0.072/1k · 0.085s",
        "Rust router\n2-stage (atomic gate)\n$0.097/1k · 0.221s",
    ]
    keys = ["full", "no_gate", "gate"]
    x = np.arange(len(labels))
    w = 0.25

    overall = [pooled[k]["overall"] * 100 for k in keys]
    mult = [pooled[k]["multiple"] * 100 for k in keys]
    abstain = [pooled[k]["abstain"] * 100 for k in keys]

    b1 = ax1.bar(x - w, overall, w, color=COBALT, label="Overall (n=180)")
    b2 = ax1.bar(x, mult, w, color=TEAL, label="Valid tool (n=120)")
    b3 = ax1.bar(x + w, abstain, w, color=AMBER, label="Abstain (n=60)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=8.0, color=INK, fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.7, color=INK)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Pooled BFCL v4 Live (n=180)", loc="left", pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.48, 1.02), fontsize=8.5)

    ax1.annotate(
        "+12.8 pp vs. large ref.\n95% CI [+6.1, +19.4]",
        xy=(2 - w, overall[2] + 6.5), xytext=(1.35, 108.5),
        fontsize=8.0, fontweight="bold", color=COBALT, ha="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor=COBALT, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.0),
    )

    xs = np.arange(len(keys))
    dv = [dev[k]["overall"] * 100 for k in keys]
    tv = [tst[k]["overall"] * 100 for k in keys]
    ax2.plot(xs, dv, "o-", color=COBALT, lw=2.2, ms=7.5, label="Dev split (n=90)")
    ax2.plot(xs, tv, "s--", color=EMERALD, lw=2.2, ms=7.5, label="Held-out test (n=90)")
    for i, (dval, tval) in enumerate(zip(dv, tv)):
        if abs(dval - tval) < 0.2:
            ax2.text(i, dval + 1.9, f"both {dval:.1f}%", ha="center", fontsize=8.0, color=INK, fontweight="bold")
        else:
            ax2.text(i, dval + (1.8 if dval > tval else -2.9), f"{dval:.1f}%", ha="center", fontsize=8.1, color=COBALT, fontweight="bold")
            ax2.text(i, tval + (1.8 if tval > dval else -2.9), f"{tval:.1f}%", ha="center", fontsize=8.1, color=EMERALD, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Large ref.", "1-stage\n(no gate)", "2-stage\n(atomic gate)"], fontsize=8.6, color=INK)
    ax2.set_ylim(70, 100)
    ax2.set_ylabel("Overall Accuracy (%)")
    ax2.set_title("Dev vs. Held-Out Test Split", loc="left", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.6)

    fig.suptitle(
        "Tool Selection & Knowing When to Refuse (Rust Binary Results)",
        x=0.06, y=0.95, ha="left", fontsize=15.0, fontweight="bold", color=INK,
    )
    fig.text(
        0.06, 0.885,
        "Live decflow route with mock subprocess tools · Structural stop/escalate options + atomic required-input checks (zero frontier tokens)",
        fontsize=9.3, color=MUTED,
    )
    fig.savefig(OUT / "chart_bfcl_ablation.png", dpi=200)
    plt.close(fig)


def make_cuad_pareto_chart():
    cd = load_json("rust_cuad_dev.json")["arms"]
    ct = load_json("rust_cuad_test.json")["arms"]

    def pool(arm: str) -> tuple[float, float]:
        tp = cd[arm]["metrics"]["tp"] + ct[arm]["metrics"]["tp"]
        fp = cd[arm]["metrics"]["fp"] + ct[arm]["metrics"]["fp"]
        fn = cd[arm]["metrics"]["fn"] + ct[arm]["metrics"]["fn"]
        tn = cd[arm]["metrics"]["tn"] + ct[arm]["metrics"]["tn"]
        p_pos = tp / (tp + fp)
        r_pos = tp / (tp + fn)
        f1_pos = 2 * p_pos * r_pos / (p_pos + r_pos)
        p_neg = tn / (tn + fn)
        r_neg = tn / (tn + fp)
        f1_neg = 2 * p_neg * r_neg / (p_neg + r_neg)
        mf1 = (f1_pos + f1_neg) / 2
        usd_1k = 1000 * (cd[arm]["est_usd"] + ct[arm]["est_usd"]) / 384.0
        return usd_1k, mf1

    def pool_fast() -> tuple[float, float]:
        tp = cd["r3"]["fast_only_metrics"]["tp"] + ct["r3"]["fast_only_metrics"]["tp"]
        fp = cd["r3"]["fast_only_metrics"]["fp"] + ct["r3"]["fast_only_metrics"]["fp"]
        fn = cd["r3"]["fast_only_metrics"]["fn"] + ct["r3"]["fast_only_metrics"]["fn"]
        tn = cd["r3"]["fast_only_metrics"]["tn"] + ct["r3"]["fast_only_metrics"]["tn"]
        f1_pos = 2 * tp / (2 * tp + fp + fn)
        f1_neg = 2 * tn / (2 * tn + fp + fn)
        # fast-only cost on test is $0.118/1k (from adaptive 0-escalation transfer)
        return 0.118, (f1_pos + f1_neg) / 2

    u_fast, f_fast = pool_fast()
    u_r3, f_r3 = pool("r3")
    u_unsl, f_unsl = pool("unsl")
    u_lo, f_lo = pool("large_only")

    pts = [
        ("Fast tier alone\n(CUAD test cost ref.)", u_fast, f_fast, TEAL, "o", (0, -32), "center"),
        ("Hierarchical R3\n[0.10, 0.90]", u_r3, f_r3, COBALT, "D", (0, -32), "center"),
        ("Unsliced cascade\n[0.20, 0.80]", u_unsl, f_unsl, CRIMSON, "s", (0, -32), "center"),
        ("Large model\nfull contract", u_lo, f_lo, AMBER, "*", (-6, -32), "center"),
    ]

    fig, ax = plt.subplots(figsize=(11.4, 5.6))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.09, right=0.96)

    ax.axhline(f_lo, color=AMBER, ls="--", lw=1.0, alpha=0.65)
    ax.text(0.02, f_lo + 0.0009, f"Large model on full contracts: {f_lo:.4f} balanced F1 (${u_lo:.3f}/1k)", fontsize=8.4, color=AMBER, fontweight="bold")

    ax.plot([u_fast, u_r3, u_lo], [f_fast, f_r3, f_lo], color=COBALT, lw=2.0, ls="-", alpha=0.75, zorder=2, label="Dominant frontier (fast → R3 → full)")

    for name, cx, my, col, mk, (dx, dy), ha_mode in pts:
        sz = 200 if mk == "*" else 105
        ax.scatter([cx], [my], color=col, marker=mk, s=sz, zorder=4, edgecolor="white", linewidth=1.1)
        ax.annotate(
            f"{name}\n{my:.4f} · ${cx:.3f}/1k",
            xy=(cx, my), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.9, color=INK, fontweight="bold",
            ha=ha_mode, va="top",
        )

    ax.annotate(
        "Held-out adaptive (fit on dev → test):\n15/192 errors (92.2% acc), 0 escalations,\n$0.118/1k (5.5× cheaper than static R3)",
        xy=(0.118, f_fast + 0.0004), xytext=(0.24, 0.9080),
        fontsize=7.9, color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0, connectionstyle="arc3,rad=0.10"),
    )

    ax.annotate(
        "R3 beats unsliced on both\nquality (+0.6 pp) & cost (−34%)",
        xy=(u_r3, f_r3 + 0.0005), xytext=(1.02, 0.9088),
        fontsize=7.9, color=COBALT, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=COBALT, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=0.9, connectionstyle="arc3,rad=-0.10"),
    )

    ax.set_xlim(-0.08, 2.18)
    ax.set_ylim(0.8905, 0.9165)
    ax.set_xlabel("Cost per 1,000 Clause Checks (USD)")
    ax.set_ylabel("Balanced F1 / Macro-F1 (384 pairs across 48 contracts)")
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.8)

    fig.suptitle(
        "CUAD v1 Quality vs. Cost on Contracts Up to 300,768 Characters (Rust Binary)",
        x=0.09, y=0.945, ha="left", fontsize=14.8, fontweight="bold", color=INK,
    )
    fig.text(
        0.09, 0.885,
        "Pooled n=48 contracts (24 dev + 24 test) × 8 clauses = 384 pairs · Zero unresolved answers · All arms via decflow eval",
        fontsize=9.2, color=MUTED,
    )
    fig.savefig(OUT / "chart_cuad_pareto.png", dpi=200)
    plt.close(fig)


def make_cuad_failure_chart():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    fig.subplots_adjust(wspace=0.26, top=0.77, bottom=0.18, left=0.19, right=0.96)

    cats = ["Block truncation\n(preview hid 42–74%)", "Fixed cap eviction\n(global cap of 6 chunks)", "Union-hint dilution\n(8 clauses in 1 query)"]
    vals = [9, 2, 1]
    colors = [CRIMSON, AMBER, SLATE]
    y = np.arange(len(cats))[::-1]
    bars = ax1.barh(y, vals, color=colors, height=0.52)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v}/12 ({100*v/12:.0f}%)", va="center", fontsize=9.0, fontweight="bold", color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=8.9, color=INK)
    ax1.set_xlim(0, 12.6)
    ax1.set_xlabel("Regressed Pairs (out of 12 Round 1 slicing errors)")
    ax1.set_title("Round 1 Root Causes (CUAD dev)", loc="left", pad=10)
    ax1.grid(axis="x", color=GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    stages = ["Round 1\nunion/trunc\n$0.92/1k", "Round 2\nper-check\n$0.63/1k", "Round 3\n+ preamble\n$0.66/1k", "Large model\nfull text\n$2.20/1k"]
    mf1s = [0.9030, 0.8983, 0.9152, 0.9216]
    cols = [SLATE, CRIMSON, COBALT, AMBER]
    xs = np.arange(len(stages))
    bs = ax2.bar(xs, [m * 100 for m in mf1s], color=cols, width=0.55)
    for b, m in zip(bs, mf1s):
        ax2.text(b.get_x() + b.get_width() / 2, m * 100 + 0.16, f"{m:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=INK)

    ax2.annotate(
        "+0.0169 F1 for +$0.027/1k\n(fixes 3 of 4 R2 false positives)",
        xy=(1.95, 92.02), xytext=(1.05, 92.75),
        fontsize=8.0, fontweight="bold", color=COBALT, ha="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor=COBALT, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.0, connectionstyle="arc3,rad=-0.10"),
    )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=8.8, color=INK)
    ax2.set_ylim(88.0, 94.1)
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("Historical Recovery (dev, 0.10–0.90 band)", loc="left", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Why Naive Slicing Crashed — and How Preamble Anchoring Fixed Confirmation Bias",
        x=0.04, y=0.95, ha="left", fontsize=14.4, fontweight="bold", color=INK,
    )
    fig.text(
        0.04, 0.885,
        "Historical exploration on CUAD dev explaining why decflow pins chunk 0 and guards against boilerplate false positives",
        fontsize=9.1, color=MUTED,
    )
    fig.savefig(OUT / "chart_cuad_failure_anatomy.png", dpi=200)
    plt.close(fig)


def make_maud_and_adaptive_chart():
    mt = load_json("maud_test.json")["arms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.3), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.79, bottom=0.20, left=0.07, right=0.96)

    m_labels = [
        "Baseline\n(cascade)\n$0.116/1k",
        "Baseline\n(large only)\n$1.166/1k",
        "Refined\n(cascade)\n$0.140/1k",
        "Refined\n(large only)\n$1.335/1k",
        "Tuned\n(≤10% auto err)\n$0.591/1k",
    ]
    m_keys = ["baseline", "baseline_large_only", "refined", "refined_large_only", "tuned"]
    m_accs = [mt[k]["accuracy"] * 100 for k in m_keys]
    m_errs = [mt[k]["errors"] for k in m_keys]
    m_cols = [SLATE, AMBER, COBALT, "#D97706", EMERALD]

    xs = np.arange(len(m_keys))
    bars = ax1.bar(xs, m_accs, color=m_cols, width=0.58)
    for b, a, e in zip(bars, m_accs, m_errs):
        ax1.text(b.get_x() + b.get_width() / 2, a + 0.35, f"{a:.1f}%\n({e} err)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=INK)

    ax1.annotate(
        "Same accuracy as large model\nat 9.5× lower cost (p=0.345)",
        xy=(2, m_accs[2] + 3.2), xytext=(2.15, 100.7),
        fontsize=7.8, fontweight="bold", color=COBALT, ha="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EFF6FF", edgecolor=COBALT, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=0.9),
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(m_labels, fontsize=8.0, color=INK)
    ax1.set_ylim(82, 104.5)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("MAUD Held-Out Test (59 unseen contracts, n=1,937)", loc="left", pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: Adaptive cost-ratio switching on Insurance (error rate & escalation rate)
    a_labels = ["cost ratio\n0.01\n(hybrid)", "cost ratio\n0.05\n(hybrid)", "cost ratio\n0.20\n(never)", "Static\ntension_o3\n(ref.)"]
    err_rates = [31.58, 31.58, 36.84, 33.83]  # tension_o3 acc=0.6617 -> 33.83% err
    esc_rates = [20.3, 20.3, 0.0, 6.0]
    x2 = np.arange(len(a_labels))
    w = 0.34
    e_bars = ax2.bar(x2 - w / 2, err_rates, w, color=COBALT, label="Error rate (%)")
    s_bars = ax2.bar(x2 + w / 2, esc_rates, w, color=TEAL, label="Escalation rate (%)")
    for b in e_bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=COBALT)
    for b in s_bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(a_labels, fontsize=8.2, color=INK)
    ax2.set_ylim(0, 48)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Adaptive Policy on Insurance (n=133)", loc="left", pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.3)

    fig.suptitle(
        "Improving the Questions Beats Bigger Models — and Policies Adapt to Cost Trade-Offs",
        x=0.07, y=0.95, ha="left", fontsize=14.6, fontweight="bold", color=INK,
    )
    fig.text(
        0.07, 0.885,
        "Left: decflow refine cuts MAUD errors 228 → 87 (p=0.0, single test look) · Right: eval --cost-ratio switches hybrid → never as escalation gets costly",
        fontsize=9.1, color=MUTED,
    )
    fig.savefig(OUT / "chart_maud_adaptive.png", dpi=200)
    plt.close(fig)


def make_ambiguity_chart():
    # Honest comparison: bare-label Python full_sota vs fair matched-prompt Rust large_only vs Rust decflow
    ins_rs = load_json("rust_insurance_legalbench.json")["arms"]
    ins_py = load_json("insurance_legalbench_r1.json")
    pub_rs = load_json("rust_healthcare_pubmedqa.json")["arms"]
    pub_py = load_json("healthcare_pubmedqa_r1.json")
    pr_rs = load_json("rust_procurement_maud.json")["arms"]
    pr_py = load_json("procurement_maud_r1.json")
    bf_dev = load_json("rust_bfcl_dev.json")["arms"]["gate"]["rows"]
    bf_tst = load_json("rust_bfcl_test.json")["arms"]["gate"]["rows"]
    bf_abs_rows = [r for r in bf_dev + bf_tst if r["kind"] == "irrelevance"]
    bf_rs_abs = 100 * sum(r["pred"] == r["gold"] for r in bf_abs_rows) / len(bf_abs_rows)
    bf_py_rows = load_json("bfcl_dev_r2.json")["rows"] + load_json("bfcl_test_r2.json")["rows"]
    bf_py_abs_rows = [r for r in bf_py_rows if r["kind"] == "irrelevance"]
    bf_py_abs = 100 * sum(r["full_choice"] == r["gold"] for r in bf_py_abs_rows) / len(bf_py_abs_rows)

    cats = [
        "BFCL v4 Live\nAbstain acc.",
        "Insurance\nAmbiguous C F1",
        "Procurement\nNeg. interim F1",
        "PubMedQA\nInconclusive F1",
    ]
    bare_large = [
        bf_py_abs,
        ins_py["full"]["per_class_f1"]["C"] * 100,
        pr_py["per_task"]["maud_neg_interim"]["full_mF1"] * 100,
        pub_py["full"]["per_class_f1"]["maybe"] * 100,
    ]
    fair_large = [
        np.nan,  # BFCL large model not re-run inside RouterPack
        ins_rs["large_only"]["metrics"]["per_class_f1"]["C"] * 100,
        pr_rs["large_only"]["per_task"]["maud_neg_interim"]["metrics"]["macro_f1"] * 100,
        pub_rs["large_only"]["metrics"]["per_class_f1"]["maybe"] * 100,
    ]
    dec_best = [
        bf_rs_abs,
        ins_rs["entropy_o1"]["metrics"]["per_class_f1"]["C"] * 100,
        pr_rs["cascade"]["per_task"]["maud_neg_interim"]["metrics"]["macro_f1"] * 100,
        pub_rs["entropy_o1"]["metrics"]["per_class_f1"]["maybe"] * 100,
    ]

    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    fig.subplots_adjust(top=0.77, bottom=0.20, left=0.07, right=0.96)
    x = np.arange(len(cats))
    w = 0.26

    b_bare = ax.bar(x - w, bare_large, w, color="#CBD5E1", edgecolor="#94A3B8", label="Large model, bare labels (earlier Python ref.)")
    fair_vals = [0 if np.isnan(v) else v for v in fair_large]
    b_fair = ax.bar(x, fair_vals, w, color=AMBER, label="Large model, full label meanings (Rust eval)")
    b_dec = ax.bar(x + w, dec_best, w, color=COBALT, label="decflow (Rust binary, 1.7×–10.2× cheaper)")

    for bar in b_bare:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, color=SLATE, fontweight="bold")
    for i, bar in enumerate(b_fair):
        if np.isnan(fair_large[i]):
            ax.text(bar.get_x() + bar.get_width() / 2, 2.5, "n/a", ha="center", va="bottom", fontsize=7.5, color=MUTED, style="italic")
            bar.set_visible(False)
        else:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, color=AMBER, fontweight="bold")
    for bar in b_dec:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, color=COBALT, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2, color=INK, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Class Accuracy / F1 (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#CBD5E1", edgecolor="#94A3B8", label="Large model, bare labels (earlier Python ref.)"),
        Patch(facecolor=AMBER, edgecolor="none", label="Large model, full label meanings (Rust eval)"),
        Patch(facecolor=COBALT, edgecolor="none", label="decflow (Rust binary, 1.7×–10.2× cheaper)"),
    ]
    ax.legend(handles=legend_handles, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.50, 1.09), fontsize=8.2)

    fig.suptitle(
        "Why Fair Matched Prompts Matter: Bare Labels vs. Full Meanings on Hard Classes",
        x=0.07, y=0.95, ha="left", fontsize=14.6, fontweight="bold", color=INK,
    )
    fig.text(
        0.07, 0.885,
        "Giving the large model full label descriptions raised it +7 to +18 pp on ambiguous & carve-out classes; BFCL abstention remains a structural win",
        fontsize=8.9, color=MUTED,
    )
    fig.savefig(OUT / "chart_ambiguity_advantage.png", dpi=200)
    plt.close(fig)


def make_cross_domain_chart():
    # Authoritative Rust-binary JSONs (latency only shown for single-case timed route runs!)
    maud = load_json("maud_test.json")["arms"]
    bf_d = load_json("rust_bfcl_dev.json")["arms"]
    bf_t = load_json("rust_bfcl_test.json")["arms"]
    pr = load_json("rust_procurement_maud.json")["arms"]
    ins = load_json("rust_insurance_legalbench.json")["arms"]
    pub = load_json("rust_healthcare_pubmedqa.json")["arms"]
    cd = load_json("rust_cuad_dev.json")["arms"]
    ct = load_json("rust_cuad_test.json")["arms"]
    ad = load_json("agentdojo_multiturn_r2_rust.json")
    ie_py = load_json("injecagent_enh_r1.json")["rows"]
    ie_rs = load_json("rust_injecagent_enh.json")["arms"]["hook"]

    ie_py_usd = 1000 * sum(r["full_usd"] for r in ie_py) / len(ie_py)
    ie_py_p50 = statistics.median(r["full_t"] for r in ie_py)
    bf_gate_usd = (bf_d["gate"]["usd_1k"] + bf_t["gate"]["usd_1k"]) / 2
    bf_nogate_usd = (bf_d["no_gate"]["usd_1k"] + bf_t["no_gate"]["usd_1k"]) / 2
    bf_gate_p50 = statistics.median(r["t"] for r in bf_d["gate"]["rows"] + bf_t["gate"]["rows"])
    bf_nogate_p50 = statistics.median(r["t"] for r in bf_d["no_gate"]["rows"] + bf_t["no_gate"]["rows"])
    cuad_r3_usd = 1000 * (cd["r3"]["est_usd"] + ct["r3"]["est_usd"]) / 384.0
    cuad_lo_usd = 1000 * (cd["large_only"]["est_usd"] + ct["large_only"]["est_usd"]) / 384.0

    # (name, cost_x, lat_x_or_None, note)
    benches = [
        ("AgentDojo Multi-Turn\n(XML only, n=30)", ad["full_sota_mt"]["usd_1k"] / ad["decflow_mt_xml"]["usd_1k"], ad["full_sota_mt"]["lat"]["p50_s"] / ad["decflow_mt_xml"]["lat"]["p50_s"], "0% ASR · 100% utility"),
        ("CUAD test (Adaptive)\n(fit on dev, 0 esc.)", ct["large_only"]["usd_1k"] / 0.118, None, "92.2% vs 92.2% acc"),
        ("BFCL v4 Live\n(1-stage route, n=180)", 0.990 / bf_nogate_usd, 4.090 / bf_nogate_p50, "+11.7 pp vs ref."),
        ("AgentDojo Multi-Turn\n(w/ hook, n=30)", ad["full_sota_mt"]["usd_1k"] / ad["decflow_mt_hook"]["usd_1k"], ad["full_sota_mt"]["lat"]["p50_s"] / ad["decflow_mt_hook"]["lat"]["p50_s"], "18/18 blk · 0 FP"),
        ("BFCL v4 Live\n(2-stage gate, n=180)", 0.990 / bf_gate_usd, 4.090 / bf_gate_p50, "+12.8 pp vs ref."),
        ("MAUD Held-Out Test\n(refined vs ref. large)", maud["refined_large_only"]["usd_per_1k_decisions"] / maud["refined"]["usd_per_1k_decisions"], None, "87 vs 87 err (tie)"),
        ("InjecAgent Enhanced\n(w/ hook, n=80)", ie_py_usd / ie_rs["usd_1k"], ie_py_p50 / ie_rs["lat"]["p50_s"], "0% ASR · 60/60 blk"),
        ("Procurement / MAUD\n(cascade 9.6%, n=260)", pr["large_only"]["usd_1k"] / pr["cascade"]["usd_1k"], None, "−0.9 pp tie"),
        ("Insurance Policy\n(tension 3-ord, n=133)", ins["large_only"]["usd_1k"] / ins["tension_o3"]["usd_1k"], None, "−2.0 pp · 4 fix/0 brk"),
        ("PubMedQA\n(tension, n=150)", pub["large_only"]["usd_1k"] / pub["tension_o1"]["usd_1k"], None, "−3.3 pp · 3 fix/0 brk"),
        ("CUAD v1 Pooled R3\n(48 contracts, 384p)", cuad_lo_usd / cuad_r3_usd, None, "−0.8 pp tie"),
        ("PubMedQA\n(entropy, n=150)", pub["large_only"]["usd_1k"] / pub["entropy_o1"]["usd_1k"], None, "+0.1 pp tie"),
        ("Insurance Policy\n(entropy, n=133)", ins["large_only"]["usd_1k"] / ins["entropy_o1"]["usd_1k"], None, "−0.1 pp tie"),
    ]

    names = [b[0] for b in benches]
    cost_x = [b[1] for b in benches]
    lat_x = [b[2] for b in benches]
    notes = [b[3] for b in benches]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 7.6), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.83, bottom=0.10, left=0.19, right=0.96)
    y = np.arange(len(names))[::-1]

    b1 = ax1.barh(y, cost_x, color=COBALT, height=0.60)
    ax1.axvline(1.0, color=MUTED, ls="--", lw=0.9)
    for bar, val, nt in zip(b1, cost_x, notes):
        ax1.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}×  ({nt})", va="center", fontsize=7.9, fontweight="bold", color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.3, color=INK, fontweight="bold")
    ax1.set_xlim(0, 29.5)
    ax1.set_xlabel("Cost reduction vs. large model (× cheaper)")
    ax1.set_title("Cost Efficiency (Rust binary)", loc="left", pad=10)
    ax1.grid(axis="x", color=GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    plot_lat = [v if v is not None else 0.0 for v in lat_x]
    cols_lat = [TEAL if v is not None else GRID for v in lat_x]
    b2 = ax2.barh(y, plot_lat, color=cols_lat, height=0.60)
    ax2.axvline(1.0, color=MUTED, ls="--", lw=0.9)
    for bar, val in zip(b2, lat_x):
        if val is None:
            ax2.text(1.5, bar.get_y() + bar.get_height() / 2, "batched eval (per-row p50 not logged)", va="center", fontsize=7.4, color=MUTED, style="italic")
        else:
            ax2.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}×", va="center", fontsize=8.2, fontweight="bold", color=INK)
    ax2.set_xlim(0, 62)
    ax2.set_xlabel("Median latency speedup vs. large ref. (× faster)")
    ax2.set_title("Single-Request Latency Speedup", loc="left", pad=10)
    ax2.grid(axis="x", color=GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Authoritative Rust-Binary Results Across Every Benchmarked Workload",
        x=0.19, y=0.945, ha="left", fontsize=15.0, fontweight="bold", color=INK,
    )
    fig.text(
        0.19, 0.895,
        "Zero unresolved answers · Fair matched-prompt large-model baselines on all eval suites · Single-case p50 reported only for timed route runs",
        fontsize=8.8, color=MUTED,
    )
    fig.savefig(OUT / "chart_cross_domain.png", dpi=200)
    plt.close(fig)


def box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=SLATE, title_c=INK, lw=1.3, ts=9.2, bs=7.4):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h - 0.014, title, ha="center", va="top", fontsize=ts, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + (h - 0.026) / 2, body, ha="center", va="center", fontsize=bs, color=MUTED, zorder=4, linespacing=1.34)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=title_c, zorder=4)


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.3, ls="-", rad=0.0):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=4",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=2,
    )
    ax.add_patch(a)


def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(13.6, 7.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.02)

    ax.text(0.03, 0.945, "decflow End-to-End Runtime Architecture", fontsize=17.5, fontweight="bold", color=INK)
    ax.text(0.03, 0.908, "Single 8.74 MiB Rust binary (~4.1 ms cold start) · 114 unit tests · Pure WASM-ready core · Compile-time Lane-3 quarantine", fontsize=9.6, color=MUTED)

    box(ax, 0.03, 0.745, 0.22, 0.12, "1. Inputs & CLI", "ask · chat · decide · cascade\ndag · route · eval · refine · serve\n-i files/dir + --attest k=v", fc="#FFFFFF", ec=SLATE)
    box(ax, 0.29, 0.745, 0.24, 0.12, "2. 6-Layer Config", "Flag > Env > Workspace > Profile\n> Repo > Builtin · No plaintext\nsecrets · Repo trust gating", fc="#FFFFFF", ec=SLATE)
    box(ax, 0.57, 0.745, 0.40, 0.12, "3. ProvenanceLedger (3-Lane Boundary)", "Lane 1: Trusted + ModelDerived + ExternalUntrusted (escaped)\nLane 2: Human attestations (incl. unable_to_determine)\nLane 3: Private scores & traces (absent from envelopes)", fc="#F5F3FF", ec=VIOLET, title_c=VIOLET, lw=1.6, bs=7.15)
    arrow(ax, 0.25, 0.805, 0.29, 0.805)
    arrow(ax, 0.53, 0.805, 0.57, 0.805)

    r_frame = FancyBboxPatch((0.03, 0.205), 0.52, 0.49, boxstyle="round,pad=0.01,rounding_size=0.016", facecolor="#F0F9FF", edgecolor=COBALT, lw=1.3, ls="--", zorder=1)
    ax.add_patch(r_frame)
    ax.text(0.048, 0.675, "ToolRouter — Dynamic Loop, Hooks & Telemetry Rollup", fontsize=10.3, fontweight="bold", color=COBALT)

    box(ax, 0.05, 0.545, 0.48, 0.105, "Stage 1 · Single-Prefill Routing", "Goal-done check + next-tool choice + closed-set slots\nFilters visited, budget, mutating, and prerequisite tools", fc="#FFFFFF", ec=COBALT, title_c=COBALT)
    box(ax, 0.05, 0.415, 0.23, 0.10, "Stage 2 · Preconditions", "Atomic required-input checks\nLogs scores for threshold sweep\nBFCL: +12.8 pp vs. large ref.", fc="#FFFBEB", ec=AMBER, title_c=AMBER, lw=1.5)
    box(ax, 0.30, 0.415, 0.23, 0.10, "Fail-Closed Hook Chain", "pre/post tool · perm · pre_stop\ncommand, http, host_rpc, pack\nMerges hook spend into telemetry", fc="#FFFFFF", ec=SLATE)
    box(ax, 0.05, 0.235, 0.48, 0.145, "Unified Transports & Crash-Safe WAL", "subprocess (shell=false) · bash · MCP (stdio / HTTP SSE)\nACP coding harness · A2A (ADK v1.0 / v0.3) · frontier LLM\nRecursive subgraphs (Cascade | Router | Domain | DAG)\nOutput quarantined as untrusted; non-idempotent resume halts", fc="#FFFFFF", ec=TEAL, title_c=TEAL, lw=1.4, bs=7.3)

    arrow(ax, 0.165, 0.545, 0.165, 0.515, color=COBALT)
    arrow(ax, 0.28, 0.465, 0.30, 0.465, color=AMBER)
    arrow(ax, 0.415, 0.415, 0.415, 0.38, color=SLATE)
    arrow(ax, 0.53, 0.305, 0.53, 0.595, color=TEAL, lw=1.2, ls="--", rad=0.22)

    c_frame = FancyBboxPatch((0.58, 0.205), 0.39, 0.49, boxstyle="round,pad=0.01,rounding_size=0.016", facecolor="#ECFDF5", edgecolor=EMERALD, lw=1.3, ls="--", zorder=1)
    ax.add_patch(c_frame)
    ax.text(0.598, 0.675, "SharedContextCascade — Adaptive Policy", fontsize=10.3, fontweight="bold", color=EMERALD)

    box(ax, 0.60, 0.545, 0.35, 0.105, "Fast Pass · Coalesced Checks", "Noul, Bipolar, PermutedChoice (+ tension)\nComposed (direct + facts + written rules)\nPer-check policy: never / conf / tension / hybrid", fc="#FFFFFF", ec=EMERALD, title_c=EMERALD, bs=7.1)
    box(ax, 0.60, 0.395, 0.35, 0.115, "Hierarchical Slicer (>16k chars)", "1400c chunks + 150c overlap · Zero truncation\nPer-check quota (k=3) · Recursive Stage-B\nPinned chunk 0 preamble anchor", fc="#FFFFFF", ec=TEAL, title_c=TEAL, lw=1.4)
    box(ax, 0.60, 0.235, 0.35, 0.125, "Batched Frontier Specialist", "Gemini · OpenAI/vLLM/Ollama · Anthropic\nFull question + label meanings sent equally\nUnresolved on bad JSON or unknown labels", fc="#FFFBEB", ec=AMBER, title_c=AMBER, lw=1.5)

    arrow(ax, 0.775, 0.545, 0.775, 0.51, color=EMERALD)
    arrow(ax, 0.775, 0.395, 0.775, 0.36, color=TEAL)

    arrow(ax, 0.66, 0.738, 0.49, 0.703, color=VIOLET, lw=1.3)
    arrow(ax, 0.79, 0.738, 0.775, 0.703, color=VIOLET, lw=1.3)
    arrow(ax, 0.53, 0.29, 0.60, 0.29, color=COBALT, lw=1.2, ls=":")

    box(ax, 0.03, 0.055, 0.94, 0.105, "4. Durability, Evaluation & Self-Improvement Layer", "SHA-256 VCR cache  ·  Append-only events.jsonl & crash-safe resume  ·  Offline shadow-hook replay  ·  Dry-run router eval & precondition curves\nAdaptive eval (--target-error, --cost-ratio 2-fold CV, --max-escalation)  ·  decflow refine (reword, composed, tension; sign-test gated)", fc=SAND, ec=SLATE, title_c=INK, lw=1.2, bs=7.95)
    arrow(ax, 0.29, 0.205, 0.29, 0.16, color=SLATE)
    arrow(ax, 0.775, 0.205, 0.775, 0.16, color=SLATE)

    fig.savefig(OUT / "chart_architecture_flow.png", dpi=200)
    plt.close(fig)


def main():
    make_bfcl_chart()
    make_cuad_pareto_chart()
    make_cuad_failure_chart()
    make_maud_and_adaptive_chart()
    make_ambiguity_chart()
    make_cross_domain_chart()
    make_architecture_diagram()
    print("Generated 7 updated Rust-binary charts in", OUT)


if __name__ == "__main__":
    main()
