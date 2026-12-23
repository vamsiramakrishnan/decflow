"""Shared VCR-cached client, cost/latency accounting, and paired bootstrap stats.

Uses the exact same REST endpoints & pricing model as `decflow` Rust (`crates/decflow-core/src/telemetry.rs`),
storing SHA-256 keyed responses under `benchmarks/cache/` so Pareto sweeps & ablations cost $0.00.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Standard paid tier, USD per 1M tokens (input, output including thinking).
# Read from https://ai.google.dev/gemini-api/docs/pricing on 2026-12-23. Results recorded before
# that date, and `model_pricing` in the Rust crate, use older rates for the gemini-4 models.
PRICING = {
    "gemini-decision-2": (0.10, 0.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-helium": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
}

BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").rstrip("/")


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not key.strip():
        raise RuntimeError("GEMINI_API_KEY is not set")
    return key


def _cache_path(kind: str, payload: dict) -> Path:
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h = hashlib.sha256(canon).hexdigest()
    p = CACHE_DIR / kind / f"{h}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _send(url: str, body: bytes) -> bytes:
    headers = {"x-goog-api-key": _api_key(), "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def post_with_retry(path: str, payload: dict, retries: int = 3, send=_send, on_error=None) -> tuple[dict, float]:
    """POST without a cache. Returns the reply and the seconds the successful attempt took.

    `send(url, body)` can be replaced, for example to reuse a connection. `on_error(status, text)`
    is told about every failed attempt, so that rate limits are not hidden by the retries.
    """
    url = f"{BASE_URL}{path}"
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            raw = json.loads(send(url, body).decode("utf-8"))
            return raw, time.perf_counter() - t0
        except urllib.error.HTTPError as e:
            err: Exception = RuntimeError(f"HTTP {e.code} {path}: {e.read().decode('utf-8', errors='replace')[:400]}")
            status, retryable = e.code, e.code in (429, 500, 502, 503, 504)
        except Exception as e:
            err, status, retryable = e, 0, True
        if on_error:
            on_error(status, str(err))
        if not retryable or attempt + 1 == retries:
            raise err
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("retries must be at least 1")


def _post_cached(kind: str, path: str, payload: dict, retries: int = 3) -> tuple[dict, float, bool]:
    cp = _cache_path(kind, payload)
    if cp.exists():
        entry = json.loads(cp.read_text())
        return entry["response"], float(entry.get("elapsed_s", 0.0)), True
    raw, elapsed = post_with_retry(path, payload, retries)
    cp.write_text(json.dumps({"response": raw, "elapsed_s": elapsed}))
    return raw, elapsed, False


def decide(input_text: str, questions: dict, model: str = "gemini-decision-2") -> tuple[dict, dict, float, bool]:
    payload = {"model": model, "input": input_text, "questions": questions}
    raw, elapsed, cached = _post_cached("decide", "/v1beta/decisions", payload)
    return raw.get("answers", {}), raw.get("usage", {}), elapsed, cached


def generate(input_text: str, model: str = "gemini-4-helium", thinking_level: str = "low") -> tuple[str, dict, float, bool]:
    payload: dict = {"model": model, "input": input_text}
    if thinking_level and thinking_level != "default":
        payload["generation_config"] = {"thinking_level": thinking_level}
    raw, elapsed, cached = _post_cached("frontier", "/v1beta/interactions", payload)
    parts: list[str] = []
    for step in raw.get("steps", []):
        if step.get("type") == "model_output":
            for c in step.get("content", []):
                if c.get("type") == "text" and isinstance(c.get("text"), str):
                    parts.append(c["text"])
    text = "".join(parts) if parts else str(raw.get("output_text", ""))
    return text, raw.get("usage", {}), elapsed, cached


def usage_usd(model: str, usage: dict) -> float:
    in_rate, out_rate = PRICING.get(model, (1.00, 5.00))
    in_tok = int(usage.get("total_input_tokens", 0) or 0)
    out_tok = int(usage.get("total_output_tokens", 0) or 0)
    th_tok = int(usage.get("total_thought_tokens", 0) or 0)
    return (in_tok * in_rate + (out_tok + th_tok) * out_rate) / 1_000_000.0


def extract_json_obj(text: str) -> dict | None:
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def latency_stats(times: list[float]) -> dict:
    if not times:
        return {"mean_s": 0.0, "p50_s": 0.0, "p90_s": 0.0}
    s = sorted(times)
    return {
        "mean_s": round(statistics.mean(s), 3),
        "p50_s": round(s[len(s) // 2], 3),
        "p90_s": round(s[min(len(s) - 1, int(len(s) * 0.9))], 3),
    }


def binary_metrics(golds: list[int], preds: list[int]) -> dict:
    tp = sum(1 for g, p in zip(golds, preds) if g == 1 and p == 1)
    fp = sum(1 for g, p in zip(golds, preds) if g == 0 and p == 1)
    fn = sum(1 for g, p in zip(golds, preds) if g == 1 and p == 0)
    tn = sum(1 for g, p in zip(golds, preds) if g == 0 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    # Negative class F1 for macro-F1
    n_prec = tn / (tn + fn) if (tn + fn) else 0.0
    n_rec = tn / (tn + fp) if (tn + fp) else 0.0
    n_f1 = (2 * n_prec * n_rec / (n_prec + n_rec)) if (n_prec + n_rec) else 0.0
    acc = (tp + tn) / len(golds) if golds else 0.0
    return {
        "n": len(golds),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "acc": round(acc, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "pos_f1": round(f1, 4),
        "macro_f1": round((f1 + n_f1) / 2.0, 4),
    }


def pr_auc(golds: list[int], scores: list[float]) -> float:
    total_pos = sum(golds)
    if total_pos == 0:
        return 0.0
    pairs = sorted(zip(scores, golds), key=lambda x: -x[0])
    tp = 0
    fp = 0
    prev_rec = 0.0
    area = 0.0
    for _, g in pairs:
        if g == 1:
            tp += 1
        else:
            fp += 1
        rec = tp / total_pos
        prec = tp / (tp + fp)
        area += (rec - prev_rec) * prec
        prev_rec = rec
    return round(area, 4)


def paired_bootstrap_diff(
    golds: list[int],
    preds_a: list[int],
    preds_b: list[int],
    metric_fn,
    groups: list[str] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    pa = metric_fn(golds, preds_a)
    pb = metric_fn(golds, preds_b)
    if groups is None:
        clusters = [[i] for i in range(len(golds))]
    else:
        by_g: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            by_g.setdefault(g, []).append(i)
        clusters = list(by_g.values())
    m = len(clusters)
    diffs = []
    wins = 0
    for _ in range(n_boot):
        idxs = [row for _ in range(m) for row in clusters[rng.randrange(m)]]
        gs = [golds[i] for i in idxs]
        sa = metric_fn(gs, [preds_a[i] for i in idxs])
        sb = metric_fn(gs, [preds_b[i] for i in idxs])
        d = sa - sb
        diffs.append(d)
        if d > 0:
            wins += 1
    diffs.sort()
    return {
        "a": round(pa, 4),
        "b": round(pb, 4),
        "diff": round(pa - pb, 4),
        "ci95": [round(diffs[int(0.025 * n_boot)], 4), round(diffs[min(n_boot - 1, int(0.975 * n_boot))], 4)],
        "p_a_gt_b": round(wins / n_boot, 3),
        "clustered": groups is not None,
    }


def norm_entropy_probs(probs: dict[str, float]) -> float:
    import math
    vals = [max(0.0, float(v)) for v in probs.values()]
    s = sum(vals)
    k = len(vals)
    if s <= 0 or k <= 1:
        return 0.0
    h = -sum((v / s) * math.log(v / s) for v in vals if v > 0)
    return h / math.log(k)
