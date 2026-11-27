"""Revision 1 (R5.6): permutation flip rate against the rate expected from a guesser with the same accuracy.

For a question with k options answered by a system whose accuracy on that benchmark is a, a predictor that answers each
option order independently, right with probability a and otherwise uniformly among the k-1 wrong options, agrees with
itself across two orders with probability a^2 + (1-a)^2/(k-1). Its expected flip rate is one minus that. We average it
over the same questions as the observed permutation flip rate (perm1-3 against orig).

    python3 e4/chance_flips.py stats/gpu1/req/e4_orig.jsonl results_gpu/e4 e4/chance_flips.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

rows_p, res_dir, out_p = sys.argv[1:4]
rows = {}
for l in open(rows_p):
    r = json.loads(l)
    rows[r["id"]] = r


def load(p):
    out = {}
    for l in open(p):
        x = json.loads(l)
        if x.get("status") == "ok":
            out[x["id"]] = {k: v["choice"] for k, v in x["response"]["answers"].items()}
    return out


res = {}
for d in sorted(Path(res_dir).iterdir()):
    if not d.is_dir() or not (d / "orig.jsonl").exists():
        continue
    base = load(d / "orig.jsonl")
    hit, tot = defaultdict(int), defaultdict(int)
    for rid, ans in base.items():
        fam = rows[rid]["family"]
        for qk, c in ans.items():
            tot[fam] += 1
            hit[fam] += c == rows[rid].get("expected", {}).get(qk)
    acc = {f: hit[f] / tot[f] for f in tot}
    obs = exp_ = n = 0
    for v in ("perm1", "perm2", "perm3"):
        cur = load(d / f"{v}.jsonl")
        for rid, ans in cur.items():
            if rid not in base:
                continue
            fam = rows[rid]["family"]
            for qk, c in ans.items():
                if qk not in base[rid]:
                    continue
                k = len(rows[rid]["questions"][qk]["criteria"])
                a = acc[fam]
                n += 1
                obs += c != base[rid][qk]
                exp_ += 1 - (a * a + (1 - a) ** 2 / (k - 1))
    res[d.name] = {"questions": n, "flip_observed": obs / n, "flip_expected_same_accuracy": exp_ / n,
                   "ratio": (obs / n) / (exp_ / n)}
json.dump(res, open(out_p, "w"), indent=1)
for k, v in res.items():
    print(f"{k:28s} n={v['questions']:6d} observed={v['flip_observed']:.3f} chance-at-same-acc={v['flip_expected_same_accuracy']:.3f} ratio={v['ratio']:.2f}")
