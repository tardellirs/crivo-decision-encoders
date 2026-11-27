"""Revision 1 (R1.9d): S1-Arena unseen tasks for Crivo-17M, counting its teacher's training data too.

Crivo-17M was distilled from Crivo-150M v1, trained on the v1 mixes (mix_v1, mix_v2c, mix_v3). A task is unseen for
Crivo-17M only if it is unseen both for the v2 family (classify.py) and for the 150M v1 training files, with the same
rules (source token match on the training `src`; item overlap >= 0.5% from the 150mv1 audit).

    python3 s1arena/classify_union17.py audit_r1 audit_raw/src_counts.json s1arena/tasks.json audit_r1/s1arena_contamination.json audit_r1/s1arena_union17.json
"""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from classify import alnum, tokens  # noqa: E402

adir, srcf, tasksf, v2f, outf = sys.argv[1:6]
src = json.load(open(srcf)); tasks = json.load(open(tasksf)); v2 = json.load(open(v2f))
aud = json.load(open(f"{adir}/s1arena_audit_150mv1.json"))["per_dataset"]
v1 = {}
for f, c in src.items():
    if f.split(".")[0] in ("mix_v1", "mix_v2c", "mix_v3") and ".dev." not in f:
        for s, n in c.items():
            v1[s] = v1.get(s, 0) + n
sa = {s: alnum(s) for s in v1}
res, moved = {}, []
for t, info in sorted(tasks.items()):
    toks = tokens(t, info.get("url"))
    hits = {s: v1[s] for s, a in sa.items() if any(k in a for k in toks)}
    a = aud[t]
    rate = a["any"] / a["n"]
    c1 = "seen-test-overlap" if rate >= 0.005 else ("seen-train-split" if hits else "unseen")
    c2 = v2[t]["class"]
    res[t] = {"v2": c2, "150mv1": c1, "unseen_for_17m": c2 == "unseen" and c1 == "unseen", "v1_sources": hits,
              "v1_overlap_rate": round(rate, 4)}
    if c2 == "unseen" and c1 != "unseen":
        moved.append((t, c1))
json.dump(res, open(outf, "w"), indent=1)
print("unseen v2:", sum(r["v2"] == "unseen" for r in res.values()), "| unseen for 17M (v2 and 150M v1):",
      sum(r["unseen_for_17m"] for r in res.values()))
for t, c in moved:
    print("  not unseen for 17M:", t, c)
