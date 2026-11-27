"""Revision 1 (R5.4): seen-set scores with the overlapping test items removed.

Items flagged by the substring-fixed audit of the v2 family (audit_r1/*_hits_v2family.jsonl) are dropped; the seen
sets are rescored on the rest (S1-Arena: mean over tasks of question accuracy; BTZSC: mean over datasets of macro-F1).

    python3 stats/decontam.py stats/gpu1/item audit_r1 audit_r1/s1arena_contamination.json audit_r1/btzsc_contamination.json stats/gpu1_r1/decontam.json
"""
import json
import sys

import numpy as np

items, adir, s1c_p, btc_p, out_p = sys.argv[1:6]
s1c = json.load(open(s1c_p)); btc = json.load(open(btc_p))
SYS = ["crivo-17m", "crivo-32m", "crivo-68m", "crivo-150m", "crivo-400m", "crivo-1b", "nli-deberta-v3-large-zs2",
       "letter-qwen3-0.6b", "letter-gemma-3-1b", "reranker-32m-raw"]
res = {"s1": {}, "btzsc": {}}

# S1-Arena
cm = np.load(f"{items}/s1/common.npz", allow_pickle=True)
gid = [str(g) for g in cm["groups"]]
hits = {json.loads(l)["id"] for l in open(f"{adir}/s1arena_hits_v2family.jsonl")}
unit = cm["unit_id"]; qu = cm["qu"]; ug = cm["ug"]
uhit = np.array([str(u) in hits for u in unit])
seen = [i for i, g in enumerate(gid) if s1c[g]["class"] != "unseen"]
res["s1"]["seen_tasks"] = len(seen); res["s1"]["hit_items_in_seen"] = int(sum(uhit[ug == i].sum() for i in seen))
for s in SYS:
    m = np.load(f"{items}/s1/{s}.npz", allow_pickle=True)
    corr = m["correct"].astype(float)           # one entry per question; qu = question -> unit
    qhit = uhit[qu]; qg = ug[qu]
    full, clean = [], []
    for g in seen:
        sel = qg == g
        full.append(corr[sel].mean())
        keep = sel & ~qhit
        if keep.any():
            clean.append(corr[keep].mean())
    res["s1"][s] = {"seen_full": float(np.mean(full)), "seen_decontam": float(np.mean(clean)), "tasks_kept": len(clean)}

# BTZSC
cm = np.load(f"{items}/btzsc/common.npz", allow_pickle=True)
gid = [str(g) for g in cm["groups"]]
hits = {f"btzsc/{h['ds']}/{h['id']}" for h in map(json.loads, open(f"{adir}/btzsc_hits_v2family.jsonl"))}
unit = cm["unit_id"]; ug = cm["ug"]; ref = cm["ref"]
uhit = np.array([str(u) in hits for u in unit])
seen = [i for i, g in enumerate(gid) if btc[g]["v2"]["class"] != "unseen"]
res["btzsc"]["seen_datasets"] = len(seen); res["btzsc"]["hit_items_in_seen"] = int(sum(uhit[ug == i].sum() for i in seen))


def macro_f1(pred, gold):
    f = []
    for c in np.unique(gold):
        tp = np.sum((pred == c) & (gold == c)); fp = np.sum((pred == c) & (gold != c)); fn = np.sum((pred != c) & (gold == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


for s in SYS:
    try:
        m = np.load(f"{items}/btzsc/{s}.npz", allow_pickle=True)
    except FileNotFoundError:
        continue
    pred = m["pred"]
    full, clean = [], []
    for g in seen:
        sel = ug == g
        full.append(macro_f1(pred[sel], ref[sel]))
        keep = sel & ~uhit
        clean.append(macro_f1(pred[keep], ref[keep]))
    res["btzsc"][s] = {"seen_full": float(np.mean(full)), "seen_decontam": float(np.mean(clean))}
json.dump(res, open(out_p, "w"), indent=1)
for b in ("s1", "btzsc"):
    print(b, {k: v for k, v in res[b].items() if not isinstance(v, dict)})
    for s, v in res[b].items():
        if isinstance(v, dict):
            print(f"  {s:26s} seen {v['seen_full']:.4f} -> decontam {v['seen_decontam']:.4f}")
