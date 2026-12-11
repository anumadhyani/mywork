#!/usr/bin/env python3
"""Truthlens eval test agent.

Dataset-agnostic scheduled test runner: samples labeled images from external
datasets (via the Hugging Face datasets-server REST API — no heavy deps),
POSTs them to /api/ai-detect, computes metrics, prints a report to stdout,
and POSTs the report back to /api/eval-report for the admin dashboard.

Env vars:
  TEST_API_URL          backend base URL (default: production)
  TEST_API_KEY          API key for authenticated endpoints (required)
  TEST_AGENT_DATASETS   JSON array of dataset specs (overrides defaults)
  TEST_SAMPLE_PER_SOURCE default per-dataset sample count (default 100)
  TEST_TIMEOUT_S        per-request timeout seconds (default 60)

Dataset spec:
  {"name": str, "dataset": "org/name", "config": str, "split": str,
   "image_col": "image", "label_col": "label",
   "label_map": {"<label value>": "real"|"ai"}, "count": int}
"""

import json
import os
import random
import sys
import time
from urllib.parse import quote

import requests

API_URL = os.getenv("TEST_API_URL", "https://mywork-production.up.railway.app").rstrip("/")
API_KEY = os.getenv("TEST_API_KEY", "")
SAMPLE_PER_SOURCE = int(os.getenv("TEST_SAMPLE_PER_SOURCE", "100"))
TIMEOUT_S = float(os.getenv("TEST_TIMEOUT_S", "60"))
ROWS_API = "https://datasets-server.huggingface.co/rows"
SIZE_API = "https://datasets-server.huggingface.co/size"

AI_BANDS = {"ai", "likely_ai"}
REAL_BANDS = {"real", "likely_real"}

DEFAULT_DATASETS = [
    {
        "name": "hemg_ai_vs_real",
        "dataset": "Hemg/ai-vs-real-image-detection",
        "config": "default",
        "split": "train",
        "label_map": {"FAKE": "ai", "REAL": "real"},
        "count": 100,
    },
    {
        "name": "openfake_core",
        "dataset": "ComplexDataLab/OpenFake",
        "config": "core",
        "split": "test",
        "label_map": {"fake": "ai", "real": "real"},
        "count": 100,
    },
    {
        "name": "openfake_reddit_supp",
        "dataset": "ComplexDataLab/OpenFake",
        "config": "supplement_reddit",
        "split": "train",
        "label_map": {"fake": "ai", "real": "real"},
        "count": 50,
    },
]


def _load_dataset_specs():
    raw = os.getenv("TEST_AGENT_DATASETS")
    if not raw:
        return DEFAULT_DATASETS
    specs = json.loads(raw)
    if not isinstance(specs, list) or not specs:
        raise ValueError("TEST_AGENT_DATASETS must be a non-empty JSON array")
    return specs


def _get_with_retry(session, url, attempts=4, backoff=3.0, **kwargs):
    """GET with retries — the HF datasets-server returns intermittent 5xx."""
    last = None
    for i in range(attempts):
        try:
            resp = session.get(url, **kwargs)
            resp.raise_for_status()
            return resp
        except Exception as e:
            last = e
            if i < attempts - 1:
                time.sleep(backoff * (i + 1))
    raise last


def _num_rows(spec, session=None):
    try:
        sess = session or requests
        resp = _get_with_retry(
            sess,
            SIZE_API,
            params={"dataset": spec["dataset"], "config": spec.get("config", "default"), "split": spec["split"]},
            timeout=30,
        )
        return int(resp.json()["size"]["split"]["num_rows"])
    except Exception:
        return None


def _class_label_names(payload, label_col):
    for feat in payload.get("features", []):
        if feat.get("name") == label_col and feat.get("type", {}).get("_type") == "ClassLabel":
            return feat["type"].get("names") or []
    return None


def sample_dataset(spec, session):
    """Yield (image_bytes, true_label) tuples from an HF dataset via rows API."""
    dataset = spec["dataset"]
    config = spec.get("config", "default")
    split = spec["split"]
    image_col = spec.get("image_col", "image")
    label_col = spec.get("label_col", "label")
    label_map = spec["label_map"]
    count_env = os.getenv("TEST_SAMPLE_PER_SOURCE")
    count = int(count_env) if count_env else int(spec.get("count") or 100)

    total = _num_rows(spec, session)
    rows_resp = _get_with_retry(
        session,
        ROWS_API,
        params={"dataset": dataset, "config": config, "split": split, "offset": 0, "length": min(count, 100)},
        timeout=60,
    )
    payload = rows_resp.json()
    names = _class_label_names(payload, label_col)

    if total is None:
        total = len(payload.get("rows", []))

    # Random distinct row indices, fetched in contiguous chunks of <=100.
    indices = sorted(random.sample(range(total), min(count, total)))
    chunks = {}
    i = 0
    while i < len(indices):
        j = i
        while j + 1 < len(indices) and indices[j + 1] - indices[i] < 100:
            j += 1
        chunks[indices[i]] = indices[j]
        i = j + 1

    wanted = set(indices)
    for start, end in chunks.items():
        length = min(100, total - start)
        try:
            resp = _get_with_retry(
                session,
                ROWS_API,
                params={"dataset": dataset, "config": config, "split": split, "offset": start, "length": length},
                timeout=60,
            )
        except Exception as e:
            print(f"  chunk fetch failed at offset {start}: {type(e).__name__}: {e}")
            continue
        for entry in resp.json().get("rows", []):
            idx = entry.get("row_idx")
            if idx not in wanted:
                continue
            row = entry["row"]
            label_val = row.get(label_col)
            if names and isinstance(label_val, int) and 0 <= label_val < len(names):
                label_val = names[label_val]
            true_label = label_map.get(str(label_val)) or label_map.get(label_val)
            img = row.get(image_col) or {}
            src = img.get("src") if isinstance(img, dict) else None
            if not true_label or not src:
                continue
            try:
                img_resp = _get_with_retry(session, src, attempts=3, timeout=60)
            except Exception:
                continue
            yield img_resp.content, true_label


def _decision(band):
    band = (band or "").lower()
    if band in AI_BANDS:
        return "ai"
    if band in REAL_BANDS:
        return "real"
    return "uncertain"


def _pctile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = max(0, min(len(values) - 1, round((p / 100) * (len(values) - 1))))
    return values[k]


def _metrics(records):
    n = len(records)
    ok = [r for r in records if r["error"] is None]
    decided = [r for r in ok if r["decision"] in ("ai", "real")]
    correct = [r for r in decided if r["decision"] == r["true"]]
    reals = [r for r in ok if r["true"] == "real"]
    fakes = [r for r in ok if r["true"] == "ai"]
    real_fp = [r for r in reals if r["decision"] == "ai"]
    ai_hits = [r for r in fakes if r["decision"] == "ai"]
    uncertain = [r for r in ok if r["decision"] == "uncertain"]
    lat = [r["latency_ms"] for r in ok]
    return {
        "n": n,
        "errors": n - len(ok),
        "decided": len(decided),
        "accuracy_decided": round(len(correct) / len(decided), 4) if decided else None,
        "accuracy_all": round(len(correct) / len(ok), 4) if ok else None,
        "real_fp_rate": round(len(real_fp) / len(reals), 4) if reals else None,
        "ai_recall": round(len(ai_hits) / len(fakes), 4) if fakes else None,
        "uncertain_share": round(len(uncertain) / len(ok), 4) if ok else None,
        "latency_p50_ms": _pctile(lat, 50),
        "latency_p95_ms": _pctile(lat, 95),
        "latency_max_ms": max(lat) if lat else None,
    }


def run():
    if not API_KEY:
        print("TEST_API_KEY is required", file=sys.stderr)
        return 2

    specs = _load_dataset_specs()
    session = requests.Session()
    api_headers = {"X-API-Key": API_KEY}

    all_records = []
    per_source = {}
    for spec in specs:
        name = spec.get("name") or spec["dataset"]
        records = []
        try:
            for img_bytes, true_label in sample_dataset(spec, session):
                t0 = time.time()
                rec = {"true": true_label, "decision": None, "band": None, "p_ai": None,
                       "latency_ms": None, "error": None, "http": None}
                try:
                    resp = session.post(
                        f"{API_URL}/api/ai-detect",
                        files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
                        headers=api_headers,
                        timeout=TIMEOUT_S,
                    )
                    rec["latency_ms"] = int((time.time() - t0) * 1000)
                    rec["http"] = resp.status_code
                    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    if resp.status_code == 200 and data.get("status") == "success":
                        rec["band"] = data.get("band")
                        rec["p_ai"] = data.get("p_ai")
                        rec["decision"] = _decision(rec["band"])
                    else:
                        rec["error"] = data.get("error") or f"http_{resp.status_code}"
                except Exception as e:
                    rec["latency_ms"] = int((time.time() - t0) * 1000)
                    rec["error"] = f"{type(e).__name__}: {e}"[:200]
                records.append(rec)
        except Exception as e:
            print(f"[{name}] dataset fetch failed: {type(e).__name__}: {e}")
        per_source[name] = _metrics(records)
        all_records.extend(records)
        print(f"[{name}] done: {per_source[name]}")

    overall = _metrics(all_records)
    report = {
        "agent": "truthlens-test-agent",
        "version": 1,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "api_url": API_URL,
        "datasets": [{"name": s.get("name"), "dataset": s["dataset"], "config": s.get("config"), "split": s["split"]} for s in specs],
        "per_source": per_source,
        "overall": overall,
    }

    print("\n=== Truthlens eval report ===")
    print(json.dumps(report, indent=2))

    try:
        resp = session.post(f"{API_URL}/api/eval-report", json=report, headers=api_headers, timeout=30)
        print(f"report upload: {resp.status_code} {resp.text[:200]}")
    except Exception as e:
        print(f"report upload failed: {type(e).__name__}: {e}", file=sys.stderr)

    return 0 if overall["n"] and overall["errors"] < overall["n"] else 1


if __name__ == "__main__":
    sys.exit(run())
