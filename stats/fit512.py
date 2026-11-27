"""Revision 1 (R4.5, R1.5): S1-Arena comparison restricted to the requests that DeBERTa-v3-large zs-v2 reads whole
(every question's premise + hypothesis within its 512-token limit), from the tokenizer census of gpu5/count_limits.py
(--per_request) and the existing item arrays (stats/gpu1/item/s1). Macro accuracy over tasks (each task's accuracy on
its fitting questions; tasks with no fitting request dropped), on unseen and all tasks; paired item bootstrap
stratified by task (B = 2,000, seed 0) for each Crivo minus DeBERTa, plus the task bootstrap.

    python3 stats/fit512.py gpu5/counts_s1_deberta_perreq.jsonl stats/gpu1/item/s1 audit_r1/s1arena_contamination.json stats/fit512.json
"""
import json
import sys

import numpy as np

per_p, item_d, contam_p, out_p = sys.argv[1:5]
st = {json.loads(l)["id"]: json.loads(l)["status"] for l in open(per_p)}
c = np.load(f"{item_d}/common.npz", allow_pickle=True)
qu, ug, groups, uid = c["qu"], c["ug"], c["groups"], c["unit_id"]
contam = json.load(open(contam_p))
fit_u = np.array([st.get(u) == "fit" for u in uid])
fit_q = fit_u[qu]; task_q = ug[qu]
SYS = ["crivo-17m", "crivo-32m", "crivo-68m", "crivo-150m", "crivo-400m", "crivo-1b", "nli-deberta-v3-large-zs2"]
corr = {s: np.load(f"{item_d}/{s}.npz")["correct"].astype(float) for s in SYS}
rng = np.random.default_rng(0); B = 2000
out = {"requests_fit": int(fit_u.sum()), "requests": int(len(uid))}
for sub in ("unseen", "all"):
    tasks = [t for t in range(len(groups)) if (sub == "all" or contam.get(str(groups[t]), {}).get("class") == "unseen")]
    idx = {t: np.where(fit_q & (task_q == t))[0] for t in tasks}
    tasks = [t for t in tasks if len(idx[t])]
    acc = {s: np.array([corr[s][idx[t]].mean() for t in tasks]) for s in SYS}
    # item bootstrap: resample questions within each task (same draws for all systems)
    bt = {s: np.zeros(B) for s in SYS}
    draws = {t: rng.integers(0, len(idx[t]), size=(B, len(idx[t]))) for t in tasks}
    for s in SYS:
        m = np.stack([corr[s][idx[t]][draws[t]].mean(1) for t in tasks], 1)  # B x T
        bt[s] = m.mean(1)
    tb = rng.integers(0, len(tasks), size=(B, len(tasks)))
    res = {"tasks": len(tasks), "questions": int(sum(len(v) for v in idx.values())), "systems": {}}
    for s in SYS:
        res["systems"][s] = {"acc": float(acc[s].mean())}
        if s != SYS[-1]:
            d = acc[s] - acc[SYS[-1]]
            di = bt[s] - bt[SYS[-1]]
            dt = d[tb].mean(1)
            res["systems"][s].update({"diff": float(d.mean()), "item_ci95": [float(np.percentile(di, 2.5)), float(np.percentile(di, 97.5))],
                                      "task_ci95": [float(np.percentile(dt, 2.5)), float(np.percentile(dt, 97.5))]})
    out[sub] = res
    print(sub, res["tasks"], "tasks", res["questions"], "questions")
    for s in SYS:
        r = res["systems"][s]; print(f"  {s:26s} {r['acc']:.3f}", f"{r.get('diff', 0):+.3f} item {np.round(r.get('item_ci95', [0, 0]), 3)} task {np.round(r.get('task_ci95', [0, 0]), 3)}" if 'diff' in r else "")
json.dump(out, open(out_p, "w"), indent=1)
