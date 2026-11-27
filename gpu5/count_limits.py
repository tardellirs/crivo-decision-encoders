"""Input-limit census of a baseline on a request file, with the tokenizer only (no weights): per question, the native
input length and whether the engine reads it whole (fit), reads it cut (truncated: the engine's own truncation, or for
the NLI baselines of the paper the premise cut at 512 / 1,024), or cannot read it (unsupported). For NLIWindowEngine
also the number of (window, option) pairs, i.e. the cost relative to one pass per option.

    python count_limits.py --engine engines5:NLIWindowEngine --opt model=MoritzLaurer/deberta-v3-large-zeroshot-v2.0 \
        --requests s1_all.jsonl --out counts.json [--limit N] [--contam s1arena/contamination.json]

Writes {questions: {status: n}, requests: {status: n} (a request takes its worst question status), by_class (S1-Arena
unseen/seen tasks when --contam is given), pairs/options totals}. Engine options as run_requests.py (--opt k=v);
load_model=0 is added automatically.
"""
import argparse
import importlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
RANK = {"fit": 0, "truncated_in_original": 1, "truncated": 1, "unsupported": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True); ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--contam")
    ap.add_argument("--per_request", help="revision 1: jsonl of {id, status (worst question), tokens (max)} per request")
    a = ap.parse_args()
    mod, cls = a.engine.split(":")
    eng = getattr(importlib.import_module(mod), cls)(**dict(o.split("=", 1) for o in a.opt), load_model="0")
    contam = json.load(open(a.contam)) if a.contam else {}
    qs, rq, by_cls = Counter(), Counter(), defaultdict(Counter)
    pairs = opts = 0
    lengths = []
    t0 = time.time()
    pr = open(a.per_request, "w") if a.per_request else None
    with open(a.requests) as f:
        for i, l in enumerate(f):
            if a.limit and i >= a.limit:
                break
            r = json.loads(l)
            p = eng.plan(r["state"], r["questions"])
            worst = "fit"
            for k, v in p.items():
                qs[v["status"]] += 1
                if RANK.get(v["status"], 0) > RANK.get(worst, 0):
                    worst = v["status"]
                pairs += v.get("pairs") or 0; opts += v.get("options") or 0
                if v.get("tokens"):
                    lengths.append(v["tokens"])
            rq[worst] += 1
            if pr:
                pr.write(json.dumps({"id": r["id"], "status": worst, "tokens": max([v.get("tokens") or 0 for v in p.values()] or [0])}) + "\n")
            task = (r.get("family") or "").removeprefix("s1arena/") or r["id"].split(":")[0].replace(".", "/")
            c = contam.get(task, {}).get("class") if contam else None
            if c:
                by_cls[c][worst] += 1
            if i % 5000 == 0:
                print(i, dict(rq), f"{time.time() - t0:.0f}s", flush=True)
    lengths.sort()
    out = {"engine": getattr(eng, "name", a.engine), "requests_file": a.requests, "questions": dict(qs), "requests": dict(rq),
           "requests_by_class": {k: dict(v) for k, v in by_cls.items()},
           "pairs_windowed": pairs or None, "pairs_one_window": opts or None,
           "cost_multiplier": (pairs / opts) if opts else None,
           "tokens_median": lengths[len(lengths) // 2] if lengths else None,
           "tokens_p95": lengths[int(len(lengths) * 0.95)] if lengths else None, "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
