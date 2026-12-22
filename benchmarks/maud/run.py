"""Run the MAUD benchmark through the release binary.

  python3 benchmarks/maud/run.py consent    # one known bad question, six ways
  python3 benchmarks/maud/run.py baseline   # 34 questions on the training contracts
  python3 benchmarks/maud/run.py refine     # let decflow repair the worst ones
  python3 benchmarks/maud/run.py tune       # choose thresholds for an error target
  python3 benchmarks/maud/run.py test       # once, on contracts nothing above has seen

Every model call is cached, so an interrupted stage continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "benchmarks" / "data" / "maud"
OUT = DATA / "out"
RESULTS = ROOT / "benchmarks" / "results"
BINARY = ROOT / "target" / "release" / "decflow"
TARGET_ERROR = 0.10


def decflow(*args: str | Path) -> dict:
    cmd = [str(BINARY), *map(str, args)]
    done = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if done.returncode != 0:
        raise SystemExit(f"\ndecflow {args[0]} failed (exit {done.returncode}). See the message above.")
    return json.loads(done.stdout)


def large_model_only(pack: Path) -> Path:
    """The same pack with every check sent straight to the large model."""
    text = pack.read_text(encoding="utf-8")
    setting = "bypass_above_chars = 0\n"
    if "\n[config]\n" in text:
        text = text.replace("\n[config]\n", f"\n[config]\n{setting}", 1)
    else:
        text = text.replace("\n[[checks]]\n", f"\n[config]\n{setting}\n[[checks]]\n", 1)
    out = OUT / f"{pack.stem}_large_only.toml"
    out.write_text(text, encoding="utf-8")
    return out


def run_arm(name: str, pack: Path, dataset: Path, jobs: int, *extra: str | Path) -> dict:
    print(f"\n{name}", flush=True)
    rows = OUT / f"{dataset.stem}_{name}.jsonl"
    report = decflow(
        "eval", "--pack", pack, "--dataset", dataset, "--rows-out", rows, "--jobs", str(jobs),
        "--resamples", "1", "--vcr", "auto", "--vcr-dir", ROOT / "benchmarks" / "cache", "--progress", *extra,
    )
    decisions = [json.loads(line) for line in rows.read_text(encoding="utf-8").splitlines()]
    n = len(decisions)
    return {
        "name": name,
        "decisions": decisions,
        "report": report,
        "summary": {
            **report["totals"],
            "accuracy": round(1 - report["totals"]["errors"] / n, 4),
            "usd_per_1k_decisions": round(1000 * report["telemetry"]["est_usd"] / n, 3),
            "large_model_calls": report["telemetry"]["frontier_calls"],
        },
    }


def fast_only(arm: dict) -> dict:
    """The same run, had every fast answer been accepted."""
    decisions = [{**d, "final": d["fast"], "escalated": False} for d in arm["decisions"]]
    errors = sum(d["final"] != d["gold"] for d in decisions)
    n = len(decisions)
    return {"name": arm["name"] + " (fast answers only)", "decisions": decisions,
            "summary": {"decisions": n, "errors": errors, "accuracy": round(1 - errors / n, 4)}}


def compare(before: dict, after: dict, checks: set[str] | None = None) -> dict:
    """Errors before and after, with an exact one-sided sign test by contract."""
    old = {(d["row"], d["check"]): d["final"] != d["gold"] for d in before["decisions"]}
    change: dict[str, int] = defaultdict(int)
    n = wrong_before = wrong_after = 0
    for d in after["decisions"]:
        if checks is not None and d["check"] not in checks:
            continue
        was, now = old[(d["row"], d["check"])], d["final"] != d["gold"]
        n, wrong_before, wrong_after = n + 1, wrong_before + was, wrong_after + now
        change[d["group"]] += int(now) - int(was)
    better, worse = sum(v < 0 for v in change.values()), sum(v > 0 for v in change.values())
    changed = better + worse
    p = sum(math.comb(changed, i) for i in range(better, changed + 1)) / 2**changed
    return {
        "from": before["name"], "to": after["name"], "decisions": n,
        "errors_before": wrong_before, "errors_after": wrong_after,
        "contracts_better": better, "contracts_worse": worse, "p_value": round(p, 4),
    }


def table(arms: list[dict]) -> str:
    cols = ["errors", "accuracy", "automatic", "automatic_errors", "large_model_calls", "usd_per_1k_decisions"]
    lines = ["| Arm | " + " | ".join(c.replace("_", " ") for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a in arms:
        lines.append(f"| {a['name']} | " + " | ".join(str(a["summary"].get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def save(stage: str, arms: list[dict], **extra) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "crates"], cwd=ROOT, capture_output=True, text=True).stdout)
    result = {
        "stage": stage, "commit": commit, "uncommitted_code": dirty,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms": {a["name"]: a["summary"] for a in arms}, **extra,
    }
    path = RESULTS / f"maud_{stage}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{table(arms)}\n\nSaved {path.relative_to(ROOT)}")


def by_question(arm: dict) -> list[dict]:
    return arm["report"]["questions_by_errors"]


def consent(args) -> None:
    data = DATA / "consent.jsonl"
    packs = [DATA / "baseline.toml", *(HERE / f"consent_{v}.toml" for v in ("reworded", "composed", "composed_rules_only"))]
    arms = [run_arm(p.stem, p, data, args.jobs) for p in packs]
    arms += [run_arm(p.stem + "_large_only", large_model_only(p), data, args.jobs) for p in packs[:3]]
    save("consent", arms, comparisons=[compare(arms[0], a) for a in arms[1:]],
         note="The new wording was written after reading the rare cases, so this is a demonstration, not a held-out test.")


def baseline(args) -> None:
    arm = run_arm("baseline", DATA / "baseline.toml", DATA / "train.jsonl", args.jobs)
    save("baseline", [arm, fast_only(arm)], questions_by_errors=by_question(arm))
    print("\nQuestions with the most errors:")
    for q in by_question(arm)[:12]:
        check = arm["report"]["per_check"][q["check"]]
        e = check["most_common_error"]
        print(f"  {q['errors']:>3} of {q['decisions']:<3} {q['check']}: {e['count']}x \"{e['gold']}\" answered \"{e['answered']}\"")


def refine(args) -> None:
    out = OUT / "refined.toml"
    report = decflow(
        "refine", "--pack", DATA / "baseline.toml", "--dataset", DATA / "train.jsonl", "--out", out,
        "--max-checks", str(args.max_checks), "--jobs", str(args.jobs),
        "--vcr", "auto", "--vcr-dir", ROOT / "benchmarks" / "cache", "--progress",
    )
    path = RESULTS / "maud_refine.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for c in report["checks"]:
        v = c.get("on_kept_back_documents")
        numbers = f" ({v['errors_before']} to {v['errors_after']} errors, p={v['p_value']})" if v else ""
        print(f"  {c['check']}: {c['outcome']}{numbers}")
    print(f"\nRead {out.relative_to(ROOT)} before you go on. Saved {path.relative_to(ROOT)}")


def tune(args) -> None:
    refined = OUT / "refined.toml"
    arm = run_arm("tune", refined, DATA / "train.jsonl", args.jobs, "--target-error", str(TARGET_ERROR), "--pack-out", OUT / "tuned.toml")
    chosen = {k: v["threshold"] for k, v in arm["report"]["per_check"].items()}
    save("tune", [arm], target_error=TARGET_ERROR, thresholds=chosen)
    print(f"{sum(t['min_confidence'] is not None for t in chosen.values())} of {len(chosen)} questions can be answered automatically at this target")


def test(args) -> None:
    path = RESULTS / "maud_test.json"
    if path.exists() and not args.again:
        raise SystemExit(f"{path.relative_to(ROOT)} exists. A second look at the test contracts is no longer a clean test. Use --again if you mean it.")
    if not (OUT / "tuned.toml").exists():
        raise SystemExit("Run the refine and tune stages first.")
    data = DATA / "test.jsonl"
    packs = {"baseline": DATA / "baseline.toml", "refined": OUT / "refined.toml", "tuned": OUT / "tuned.toml"}
    arms = {n: run_arm(n, p, data, args.jobs) for n, p in packs.items()}
    for n in ("baseline", "refined"):
        arms[f"{n}_large_only"] = run_arm(f"{n}_large_only", large_model_only(packs[n]), data, args.jobs)
    changed = set(json.loads((RESULTS / "maud_refine.json").read_text(encoding="utf-8"))["changed"])
    rest = {d["check"] for d in arms["baseline"]["decisions"]} - changed
    comparisons = {
        "all questions": compare(arms["baseline"], arms["refined"]),
        "changed questions": compare(arms["baseline"], arms["refined"], changed),
        "unchanged questions": compare(arms["baseline"], arms["refined"], rest),
        "refined against the large model alone": compare(arms["baseline_large_only"], arms["refined"]),
        "same wording, large model alone": compare(arms["refined_large_only"], arms["refined"]),
    }
    save("test", [arms["baseline"], fast_only(arms["baseline"]), *list(arms.values())[1:]],
         changed_questions=sorted(changed), comparisons=comparisons, target_error=TARGET_ERROR,
         questions_by_errors=by_question(arms["refined"]), looked_before=path.exists())
    for name, c in comparisons.items():
        print(f"  {name}: {c['errors_before']} to {c['errors_after']} errors, "
              f"{c['contracts_better']} contracts better, {c['contracts_worse']} worse, p={c['p_value']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = {f.__name__: f for f in (consent, baseline, refine, tune, test)}
    ap.add_argument("stage", choices=stages)
    ap.add_argument("--jobs", type=int, default=4, help="texts to run at the same time")
    ap.add_argument("--max-checks", type=int, default=10, help="questions to try to repair")
    ap.add_argument("--again", action="store_true", help="run the test stage a second time")
    args = ap.parse_args()
    if not BINARY.exists():
        raise SystemExit("Build the binary first: cargo build --release --bin decflow")
    if not (DATA / "train.jsonl").exists():
        raise SystemExit("Build the data first. See benchmarks/maud/README.md.")
    OUT.mkdir(parents=True, exist_ok=True)
    stages[args.stage](args)


if __name__ == "__main__":
    main()
