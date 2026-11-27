"""Optimizer-step counts of train_ablate.py without loading the rows into memory (GPU-5, README §20).

train_ablate.py's step count is len(batches(rows, a, seed, peropt)): train/train.py's length_batches over a length
ESTIMATE of each row (joint: the row; per-option: n copies of state + instructions, train_ablate.batches). This script
streams the gzip once, keeps only the two integer estimates per row and replays length_batches exactly (same RNG
calls), so it reproduces the step counts for any seed and token budget.

    python steps.py --train sub150k.jsonl.gz --seeds 0 1 2 3 4 [--max_tokens 24576] [--max_items 128] [--check]

--check asserts the known GPU-2/3/4 numbers on sub150k: per-option totals 6858/6860/6859 (seeds 0-2) and the joint
per-epoch count 2112 (seed 0). Output: one JSON line {"rows", "joint": {seed: n}, "peropt": {seed: n}}.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random


def est_of(s: dict) -> int:
    # train/train.py length_batches, verbatim formula
    return min(len(json.dumps(s.get("state"))) + len(json.dumps(s["criteria"])) + len(str(s.get("instructions"))), 40000) // 4 + 8


def estimates(path: str, limit: int = 0):
    ej, ep = [], []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ej.append(est_of(r))
            n = 2 if r["type"] == "noul" else len(r["criteria"])   # a1a2/train_ablate.batches, per-option rows
            ep.append(est_of({"state": [r.get("state")] * n, "criteria": r["criteria"], "instructions": [r.get("instructions")] * n}))
            if limit and len(ej) >= limit:
                break
    return ej, ep


def n_batches(est: list[int], max_tokens: int, max_items: int, seed: int) -> int:
    """train.length_batches on precomputed estimates (identical RNG use: one shuffle of idx, one of batches)."""
    rng = random.Random(seed)
    idx = list(range(len(est)))
    rng.shuffle(idx)
    nb = 0
    chunk = 20000
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: est[i])
        cur, longest = 0, 0
        for i in part:
            l = max(longest, est[i])
            if cur and (l * (cur + 1) > max_tokens or cur >= max_items):
                nb += 1
                cur, l = 0, est[i]
            cur += 1
            longest = l
        if cur:
            nb += 1
    # the final rng.shuffle(batches) does not change the count
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max_tokens", type=int, default=24576)
    ap.add_argument("--max_items", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ej, ep = estimates(a.train, a.limit)
    out = {"rows": len(ej), "max_tokens": a.max_tokens, "max_items": a.max_items,
           "joint": {s: n_batches(ej, a.max_tokens, a.max_items, s) for s in a.seeds},
           "peropt": {s: n_batches(ep, a.max_tokens, a.max_items, s) for s in a.seeds}}
    print(json.dumps(out))
    if a.check:
        assert out["peropt"].get(0) == 6858 and out["peropt"].get(1) == 6860 and out["peropt"].get(2) == 6859, out["peropt"]
        assert out["joint"].get(0) == 2112, out["joint"]
        print("check ok: per-option 6858/6860/6859 and joint 2112 reproduced")


if __name__ == "__main__":
    main()
