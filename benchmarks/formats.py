"""How well does a plain request work, across formats and fields?

    python3 benchmarks/formats.py get          # public labelled data, into benchmarks/data/formats
    python3 benchmarks/formats.py run          # draft a pack from one sentence, run it, score it

The large model writes each pack from the sentence below and never sees an answer. Then `decflow tag`
runs that pack twice: as usual, and with the large model alone. Costs about $3.
"""
import json, os, random, re, subprocess, sys, tarfile, tempfile, time, tomllib, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data" / "formats"
DECFLOW = HERE.parent / "target" / "release" / "decflow"

# name: (kind, where, items per label, request). {} in a request becomes the labels.
SETS = {
    "news": ("text", ("fancyzhx/ag_news", "default", "test", "text", "label"), 50, "Sort these news stories into our four desks: {}."),
    "mail": ("text", ("SetFit/enron_spam", "default", "test", "text", "label_text"), 100, "Which of these mails are spam and which are ham, that is, real mail?"),
    "support": ("text", ("PolyAI/banking77", "default", "test", "text", "label"), 3, "Customers of our banking app wrote these. Tell me what each one is about, as one of: {}."),
    "law": ("text", ("nguha/legalbench", "unfair_tos", "test", "text", "answer"), 25, "These are sentences from terms of service. Which kind of clause that is risky for the consumer is each, if any? Use: {}. Most sentences are Other."),
    "medicine": ("text", ("gretelai/symptom_to_diagnosis", "default", "test", "input_text", "output_text"), 10, "Patients describe their symptoms. Which of these is the most likely diagnosis: {}?"),
    "scans": ("file", ("nielsr/rvl_cdip_10_examples_per_class", "default", "test", "image", "label"), 10, "We scanned a cabinet of old office papers. What kind of paper is each: {}?"),
    "photos": ("file", ("timm/oxford-iiit-pet", "default", "test", "image", "label"), 5, "Which breed is the animal in each photo: {}?"),
    "calls": ("file", ("PolyAI/minds14", "en-US", "train", "audio", "intent_class"), 14, "These are recordings of people calling our bank. What does each caller want: {}?"),
    "papers": ("pdf", ("cs.CV", "cs.CL", "econ.GN", "astro-ph.GA", "q-bio.NC", "math.NT"), 10, "Sort these research papers by arXiv category: cs.CV (computer vision), cs.CL (language), econ.GN (economics), astro-ph.GA (galaxies), q-bio.NC (neurons and cognition), math.NT (number theory)."),
    "video": ("video", None, 12, "What is happening in each clip: {}?"),
}


def fetch(url):
    for wait in (2, 5, 15, 30, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=90).read()
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def rows(source):
    """Every row of a small set, or 2,000 rows from random places of a large one."""
    dataset, config, split, _, _ = source
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "length": 100}) + "&offset={}"
    first = json.loads(fetch(url.format(0)))
    names = {f["name"]: f["type"].get("names") for f in first["features"]}
    offsets = list(range(0, first["num_rows_total"], 100))
    if len(offsets) > 20 and "banking" not in dataset and "pet" not in dataset and "legal" not in dataset:
        offsets = random.sample(offsets, 20)
    with ThreadPoolExecutor(4) as pool:
        for page in pool.map(lambda o: json.loads(fetch(url.format(o))), offsets):
            for r in page["rows"]:
                yield {k: names[k][v] if names.get(k) and isinstance(v, int) else v for k, v in r["row"].items()}


def balanced(pairs, per_label):
    pairs = list(pairs)
    random.shuffle(pairs)
    kept, count = [], {}
    for item, label in pairs:
        if count.get(label, 0) < per_label:
            count[label] = count.get(label, 0) + 1
            kept.append((item, label))
    return kept


def get(name):
    kind, source, per_label, _ = SETS[name]
    random.seed(7)
    out = DATA / name
    if (out / "gold.jsonl").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    gold = []
    if kind in ("text", "file"):
        _, _, _, item, label = source
        for i, (value, answer) in enumerate(balanced(((r[item], r[label]) for r in rows(source)), per_label)):
            if kind == "file":
                url = (value[0] if isinstance(value, list) else value)["src"]
                path = out / f"{i:04}{Path(urllib.parse.urlparse(url).path).suffix}"
                path.write_bytes(fetch(url))
                value = path.name
            gold.append((value, str(answer).strip()))
    elif kind == "pdf":
        for category in source:
            feed = fetch(f"https://export.arxiv.org/api/query?search_query=cat:{category}&start=200&max_results=40&sortBy=submittedDate").decode()
            found = re.findall(r"<id>http://arxiv.org/abs/(\S+?)</id>.*?<arxiv:primary_category[^>]*term=\"(\S+?)\"", feed, re.S)
            for paper in [p for p, primary in found if primary == category][:per_label]:
                time.sleep(3)  # what arXiv asks for
                path = out / f"{len(gold):04}.pdf"
                path.write_bytes(fetch(f"https://arxiv.org/pdf/{paper}"))
                gold.append((path.name, category))
    else:
        archive = out / "all.tar.gz"
        archive.write_bytes(fetch("https://huggingface.co/datasets/sayakpaul/ucf101-subset/resolve/main/UCF101_subset.tar.gz"))
        with tarfile.open(archive) as tar:
            clips = [(m, Path(m.name).parent.name) for m in tar.getmembers() if m.name.endswith(".avi")]
            for i, (member, label) in enumerate(balanced(clips, per_label)):
                path = out / f"{i:04}.mp4"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0", "-pix_fmt", "yuv420p", path], input=tar.extractfile(member).read(), check=True)
                gold.append((path.name, label))
        archive.unlink()
    (out / "gold.jsonl").write_text("".join(json.dumps({"item": v, "gold": g}) + "\n" for v, g in gold))
    print(name, len(gold), "items,", len({g for _, g in gold}), "labels", flush=True)


def tag(pack, name, items):
    """Answers by item, dollars and seconds. The cost line is only printed to a terminal."""
    ours, theirs = os.openpty()
    start, said = time.time(), b""
    with tempfile.TemporaryFile("w+") as out:
        done = subprocess.Popen([DECFLOW, "tag", pack, *items], cwd=DATA / name, stdout=out, stderr=theirs)
        os.close(theirs)
        try:
            while chunk := os.read(ours, 65536):
                said += chunk
        except OSError:  # decflow has ended
            pass
        done.wait()
        seconds = time.time() - start
        out.seek(0)
        lines = [json.loads(line) for line in out]
    said = said.decode()
    return {r.get("file", r.get("id")): r for r in lines}, float(re.search(r"about \$([\d.]+)", said)[1]), seconds, said


def run(name):
    kind, _, _, request = SETS[name]
    here = DATA / name
    gold = [json.loads(line) for line in (here / "gold.jsonl").open()]
    labels = sorted({g["gold"] for g in gold})
    pack = here / "pack.toml"
    if not pack.exists():
        pack.write_text(subprocess.run([DECFLOW, "draft", request.format(", ".join(labels))], stdout=subprocess.PIPE, text=True, check=True).stdout)
    checks = tomllib.loads(pack.read_text())["checks"]
    check = max(checks, key=lambda c: len(set(c.get("criteria", {})) & set(labels)))
    if kind == "text":
        (here / "items.jsonl").write_text("".join(json.dumps({"id": i, "text": g["item"]}) + "\n" for i, g in enumerate(gold)))
        items, truth = ["--lines", "items.jsonl"], {i: g["gold"] for i, g in enumerate(gold)}
    else:
        items, truth = [g["item"] for g in gold], {g["item"]: g["gold"] for g in gold}
    (here / "large.toml").write_text(pack.read_text() + "\n[config]\nbypass_above_chars = 0\n")
    result = {"set": name, "items": len(gold), "labels": len(labels), "request": request, "missing_labels": sorted(set(labels) - set(check.get("criteria", {})))}
    right = {}
    for arm, file in (("decflow", pack), ("large", here / "large.toml")):
        answers, usd, seconds, said = tag(file, name, items)
        (here / f"{arm}.log").write_text(said)
        right[arm] = [answers.get(i, {}).get(check["key"]) == label for i, label in truth.items()]
        result[arm] = {"accuracy": round(sum(right[arm]) / len(gold), 4), "usd_per_1000": round(1000 * usd / len(gold), 4), "seconds": round(seconds, 1), "failed": len(gold) - len(answers)}
    pairs = list(zip(right["decflow"], right["large"]))
    random.seed(1)
    gaps = sorted(sum(a - b for a, b in random.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(4000))
    result["gap_95"] = [round(gaps[100], 3), round(gaps[-100], 3)]
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    chosen = sys.argv[2:] or SETS
    if sys.argv[1] == "get":
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(get, chosen))
    else:
        out = HERE / "results" / "formats.json"
        old = json.loads(out.read_text()) if out.exists() else {}
        out.write_text(json.dumps(old | {name: run(name) for name in chosen}, indent=1) + "\n")
