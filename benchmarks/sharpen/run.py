"""Test `decflow sharpen` on the 34 MAUD questions. The experts' answers stand in for the author.

    python3 benchmarks/maud/build.py --maud-dir PATH       # see benchmarks/maud/README.md
    python3 benchmarks/sharpen/run.py [QUESTION ...]       # about $3 and ten minutes for all of them

The command sees unlabelled training contracts and is told the right answer only for the items it asks
about. The old and the new question then answer the test contracts, small model only.
"""
import json, re, subprocess, sys, tomllib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECFLOW, DATA, OUT = ROOT / "target/release/decflow", ROOT / "benchmarks/data/maud", ROOT / "benchmarks/data/sharpen"


def rows(split, key):
    found = [json.loads(line) for line in open(DATA / f"{split}.jsonl")]
    return [{"id": r["id"], "group": r["group"], "input": r["input"], "gold": {key: r["gold"][key]}} for r in found if key in r["gold"]]


def sharpen(key, pack, folder):
    known = {}
    for i, r in enumerate(rows("train", key)):
        (folder / f"{i:03}.txt").write_text(r["input"])
        known[r["input"][:1500].strip()] = r["gold"][key]
    with open(folder / "new.toml", "w") as out:
        command = [DECFLOW, "sharpen", pack, *sorted(folder.glob("*.txt"))]
        run = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.PIPE, text=True)
        said, asked = "", 0
        for line in run.stderr:
            said += line
            if "or Enter if none fits" in line:
                shown = said.rsplit(f"\n\n{key}: versions")[0].strip()
                right = next(answer for text, answer in known.items() if shown.endswith(text))
                run.stdin.write(right + "\n")
                run.stdin.flush()
                said, asked = "", asked + 1
    if run.wait():
        raise SystemExit(f"{key}: {said}")
    return asked, float(re.search(r"cost: \$(\S+)", said)[1])


def wrong(key, pack, folder):
    small = folder / f"{pack.stem}.small.toml"
    small.write_text(pack.read_text() + f'\n[config.escalation_policy.{key}]\nmode = "never"\n')
    (folder / "test.jsonl").write_text("\n".join(json.dumps(r) for r in rows("test", key)))
    result = folder / f"{pack.stem}.jsonl"
    subprocess.run([DECFLOW, "eval", "--pack", small, "--dataset", folder / "test.jsonl", "--vcr", "off", "--resamples", "10",
                    "--rows-out", result], check=True, stdout=subprocess.DEVNULL)
    return [(d["group"], d["fast"] != d["gold"]) for d in map(json.loads, open(result))]


def test(check):
    key, folder = check["key"], OUT / check["key"]
    folder.mkdir(parents=True, exist_ok=True)
    pack = folder / "old.toml"
    lines = [f'name = "{key}"', "[[checks]]"] + [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in check.items() if k != "criteria"]
    if "criteria" in check:
        lines += ["[checks.criteria]"] + [f"{json.dumps(k)} = {json.dumps(v, ensure_ascii=False)}" for k, v in check["criteria"].items()]
    pack.write_text("\n".join(lines) + "\n")
    asked, cost = sharpen(key, pack, folder)
    return key, asked, cost, wrong(key, pack, folder), wrong(key, folder / "new.toml", folder)


checks = tomllib.load(open(DATA / "baseline.toml", "rb"))["checks"]
checks = [c for c in checks if not sys.argv[1:] or c["key"] in sys.argv[1:]]
with ThreadPoolExecutor(6) as pool:
    done = list(pool.map(test, checks))
change = defaultdict(int)
for _, _, _, old, new in done:
    for (contract, before), (_, after) in zip(old, new):
        change[contract] += after - before
better, worse = sum(c < 0 for c in change.values()), sum(c > 0 for c in change.values())
n = better + worse
print(json.dumps({
    "answers_from_the_author": sum(d[1] for d in done), "usd_to_sharpen": round(sum(d[2] for d in done), 2),
    "decisions": sum(len(d[3]) for d in done), "wrong_before": sum(w for d in done for _, w in d[3]), "wrong_after": sum(w for d in done for _, w in d[4]),
    "contracts": {"better": better, "worse": worse, "same": len(change) - n},
    "p": min(1, 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2**n),
    "questions": {k: {"asked": a, "wrong_before": sum(w for _, w in o), "wrong_after": sum(w for _, w in new), "of": len(o)} for k, a, _, o, new in done},
}, indent=1))
