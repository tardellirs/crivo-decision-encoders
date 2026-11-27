"""Revision 1 (R4.10, R5.6): paired CPU latency of the 32M joint (released Crivo-32M) and per-option (P s0) readers,
1,000 lat1000 requests, 16 threads, two alternating passes (results_cpu/e6cpu_r1). Per request the two passes are
averaged; 95% intervals from a request-level bootstrap (B = 2,000, seed 0).

    python3 e6/cpu_r1_stats.py results_cpu/e6cpu_r1 results_cpu/e6cpu_r1/stats.json
"""
import json
import sys
from collections import defaultdict

import numpy as np

d, out = sys.argv[1:3]


def load(n):
    ms = defaultdict(list)
    for p in ("a", "b"):
        for l in open(f"{d}/{n}.{p}.per.jsonl"):
            x = json.loads(l)
            if x.get("status") == "ok":
                ms[x["id"]].append(x["ms"])
    return {k: float(np.mean(v)) for k, v in ms.items() if len(v) == 2}


J, P = load("joint"), load("per")
ids = sorted(set(J) & set(P))
j = np.array([J[i] for i in ids]); p = np.array([P[i] for i in ids])
rng = np.random.default_rng(0)
B = rng.integers(0, len(ids), size=(2000, len(ids)))


def ci(f):
    v = np.array([f(j[b], p[b]) for b in B]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


res = {"requests": len(ids), "cpu": open(f"{d}/cpu.txt").read().splitlines()[1].split(":", 1)[1].strip(), "threads": 16}
for name, a in (("joint", j), ("per_option", p)):
    res[name] = {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "p95_ms": float(np.percentile(a, 95))}
    res[name]["median_ci"] = ci(lambda x, y, a=name: np.median(x if a == "joint" else y))
    res[name]["mean_ci"] = ci(lambda x, y, a=name: (x if a == "joint" else y).mean())
res["ratio_median"] = float(np.median(p) / np.median(j)); res["ratio_median_ci"] = ci(lambda x, y: np.median(y) / np.median(x))
res["ratio_mean"] = float(p.mean() / j.mean()); res["ratio_mean_ci"] = ci(lambda x, y: y.mean() / x.mean())
res["ratio_p95"] = float(np.percentile(p, 95) / np.percentile(j, 95)); res["ratio_p95_ci"] = ci(lambda x, y: np.percentile(y, 95) / np.percentile(x, 95))
pa = defaultdict(dict)
for n in ("joint", "per"):
    for ps in ("a", "b"):
        pa[n][ps] = json.load(open(f"{d}/{n}.{ps}.json"))["median_ms"]
res["pass_medians"] = pa
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "pass_medians"}, indent=1))
