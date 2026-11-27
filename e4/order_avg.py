"""Revision 1 (R4.6): accuracy and order sensitivity of the joint models when their option probabilities are averaged
over several option orders (test-time permutation averaging), from the existing E4 outputs (no new inference).

k=1: original order. k=2: mean of original and reversed. k=4: mean of original and the three random permutations.
Flip rate of the k=2 average: share of questions whose argmax differs between two disjoint 2-order averages,
(orig, perm1) against (perm2, perm3); for k=1 the same quantity is orig against perm1 (single orders).
Accuracy = question-level, over questions answered under every order used. Cost = k encoder passes per question.

    python3 e4/order_avg.py stats/gpu1/req/e4_orig.jsonl results_gpu/e4 e4/order_avg.json
"""
import json
import sys
from pathlib import Path

rows_p, res_dir, out_p = sys.argv[1:4]
rows = {json.loads(l)["id"]: json.loads(l) for l in open(rows_p)}


def load(p):
    out = {}
    for l in open(p):
        x = json.loads(l)
        if x.get("status") == "ok":
            for qk, v in x["response"]["answers"].items():
                if v.get("probabilities"):
                    out[(x["id"], qk)] = v["probabilities"]
    return out


def avg(ps):
    keys = ps[0].keys()
    return {k: sum(p.get(k, 0.0) for p in ps) / len(ps) for k in keys}


def am(p):
    return max(p, key=p.get)


res = {}
for d in sorted(Path(res_dir).iterdir()):
    if not d.is_dir() or not (d / "orig.jsonl").exists():
        continue
    V = {v: load(d / f"{v}.jsonl") for v in ("orig", "perm1", "perm2", "perm3", "rev")}
    common = set(V["orig"])
    for v in V.values():
        common &= set(v)
    gold = {q: rows[q[0]].get("expected", {}).get(q[1]) for q in common}
    out = {"questions": len(common)}
    for name, vs in (("k1", ["orig"]), ("k2", ["orig", "rev"]), ("k4", ["orig", "perm1", "perm2", "perm3"])):
        out[f"acc_{name}"] = sum(am(avg([V[v][q] for v in vs])) == gold[q] for q in common) / len(common)
    out["flip_k1"] = sum(am(V["orig"][q]) != am(V["perm1"][q]) for q in common) / len(common)
    out["flip_k2"] = sum(am(avg([V["orig"][q], V["perm1"][q]])) != am(avg([V["perm2"][q], V["perm3"][q]])) for q in common) / len(common)
    res[d.name] = out
    print(f"{d.name:26s} n={len(common)} acc k1 {out['acc_k1']:.3f} k2 {out['acc_k2']:.3f} k4 {out['acc_k4']:.3f} | flip k1 {out['flip_k1']:.3f} k2 {out['flip_k2']:.3f}")
json.dump(res, open(out_p, "w"), indent=1)
