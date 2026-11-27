"""Revision 1 (R4.10, R2.7): GPU latency of the 32M joint reader and the per-option reader, by number of options per
request and by state length (paired 1,000-request run of GPU-3; passes a and b averaged per request).

    python3 e6/latency_strata.py gpu3/inputs/lat1000.jsonl results_gpu3/e6gpu e6/latency_strata.json
"""
import json
import sys
from collections import defaultdict

import numpy as np

req_p, d, out_p = sys.argv[1:4]
reqs = {}
for l in open(req_p):
    r = json.loads(l)
    nopt = sum(len(q.get("criteria") or []) if q.get("type") != "noul" else 2 for q in r["questions"].values())
    st = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"], ensure_ascii=False)
    reqs[r["id"]] = (nopt, len(st))
SYS = {"joint": "crivo-32m-v2", "per-option": "P_s0-request-batched"}


def load(name):
    ms = defaultdict(list)
    for p in ("a", "b"):
        for l in open(f"{d}/{name}.{p}.per.jsonl"):
            x = json.loads(l)
            if x.get("status") == "ok":
                ms[x["id"]].append(x["ms"])
    return {k: float(np.mean(v)) for k, v in ms.items()}


lat = {k: load(v) for k, v in SYS.items()}
ids = [i for i in reqs if all(i in lat[k] for k in SYS)]


def stats(v):
    v = np.array(v)
    return {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()), "p95": float(np.percentile(v, 95))}


out = {"requests": len(ids), "by_options": {}, "by_state_chars": {}}
OB = [(1, 4), (5, 16), (17, 64), (65, 10 ** 9)]
SB = [(0, 2000), (2001, 8000), (8001, 10 ** 9)]
for lo, hi in OB:
    sel = [i for i in ids if lo <= reqs[i][0] <= hi]
    out["by_options"][f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {k: stats([lat[k][i] for i in sel]) for k in SYS}
for lo, hi in SB:
    sel = [i for i in ids if lo <= reqs[i][1] <= hi]
    out["by_state_chars"][f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {k: stats([lat[k][i] for i in sel]) for k in SYS}
out["all"] = {k: stats([lat[k][i] for i in ids]) for k in SYS}
json.dump(out, open(out_p, "w"), indent=1)
for grp in ("by_options", "by_state_chars"):
    for b, v in out[grp].items():
        j, p = v["joint"], v["per-option"]
        print(f"{grp:15s} {b:>11s} n={j['n']:4d} joint med/mean/p95 {j['median']:.1f}/{j['mean']:.1f}/{j['p95']:.1f}  per-opt {p['median']:.1f}/{p['mean']:.1f}/{p['p95']:.1f}  mean ratio {p['mean']/j['mean']:.1f}x")
