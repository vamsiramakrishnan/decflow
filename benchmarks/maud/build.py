"""Build the MAUD datasets and the baseline pack.

Reads the MAUD CSV files and writes, under --out:
  baseline.toml   34 questions in LegalBench's published wording
  train.jsonl     about two thirds of the contracts, for writing and tuning packs
  test.jsonl      the other contracts, for one final run
  consent.jsonl   the consent question on every contract, for the consent demonstration

MAUD's own train and test files hold different answers from the same contracts, so they are
pooled here and split again by contract. The split depends only on the contract name. Only the
full clause texts are used. MAUD's shortened and edited copies would count a contract twice.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTIONS = json.loads((HERE / "questions.json").read_text())["questions"]


def is_test(contract: str) -> bool:
    return int(hashlib.sha256(f"decflow-maud-v1:{contract}".encode()).hexdigest(), 16) % 3 == 0


def toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def baseline_pack() -> str:
    lines = [
        'name = "maud_baseline"',
        'description = "34 MAUD questions in LegalBench\'s published wording"',
    ]
    for q in QUESTIONS:
        lines += ["", "[[checks]]"]
        if set(q["labels"]) == {"yes", "no"}:
            lines += ['kind = "noul"', f'key = "{q["key"]}"', f"instructions = {toml_str(q['question'])}"]
            continue
        lines += [
            'kind = "permuted_choice"',
            f'key = "{q["key"]}"',
            f"instructions = {toml_str(q['question'])}",
            "n_orders = 1",
            "[checks.criteria]",
        ]
        lines += [f"{toml_str(label)} = {toml_str(v['meaning'])}" for label, v in q["labels"].items()]
    return "\n".join(lines) + "\n"


def load(maud_dir: Path) -> list[dict]:
    csv.field_size_limit(10**9)
    rows = []
    for name in ("MAUD_train.csv", "MAUD_dev.csv", "MAUD_test.csv"):
        found = sorted(p for p in maud_dir.rglob(name) if "__MACOSX" not in p.parts)
        if not found:
            raise SystemExit(f"{name} not found under {maud_dir}. See benchmarks/maud/README.md.")
        with found[0].open(encoding="utf-8", newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["data_type"] == "main"]
    return rows


def dataset(rows: list[dict]) -> list[dict]:
    """One row per clause text, with every question asked about that text."""
    by_question = {q["maud_question"]: q for q in QUESTIONS}
    texts: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for r in rows:
        q = by_question.get(r["question"])
        if q is None or r["subquestion"] != "<NONE>":
            continue
        label = next(k for k, v in q["labels"].items() if v["maud"] == r["answer"])
        gold = texts[(r["contract_name"], r["text"].strip())]
        if gold.setdefault(q["key"], label) != label:
            raise SystemExit(f"{r['contract_name']} has two labels for {q['key']}")
    out = []
    count: Counter[str] = Counter()
    for (contract, text), gold in sorted(texts.items()):
        count[contract] += 1
        gold = dict(sorted(gold.items()))
        out.append({"id": f"{contract}#{count[contract]}", "group": contract, "input": text, "checks": list(gold), "gold": gold})
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    decisions = sum(len(r["gold"]) for r in rows)
    print(f"{path.name}: {len({r['group'] for r in rows})} contracts, {len(rows)} texts, {decisions} decisions")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maud-dir", type=Path, required=True, help="folder with the unpacked MAUD data.zip")
    ap.add_argument("--out", type=Path, default=HERE.parent / "data" / "maud")
    args = ap.parse_args()

    rows = dataset(load(args.maud_dir))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "baseline.toml").write_text(baseline_pack(), encoding="utf-8")
    write(args.out / "train.jsonl", [r for r in rows if not is_test(r["group"])])
    write(args.out / "test.jsonl", [r for r in rows if is_test(r["group"])])
    consent = [
        {**r, "checks": ["consent_scope"], "gold": {"consent_scope": r["gold"]["consent_scope"]}}
        for r in rows
        if "consent_scope" in r["gold"]
    ]
    write(args.out / "consent.jsonl", consent)


if __name__ == "__main__":
    main()
