"""Revision 1 (R4.7): does one temperature, fitted on a small labelled calibration set, make Crivo's probabilities usable
on unseen S1-Arena tasks?

Protocol (fixed before running): unseen tasks of the revised audit (audit_r1). In every unseen task, 10% of the requests
(seed 0, at least one) form the calibration set; the rest is the test set. One temperature T per model is fitted on the
pooled calibration questions by minimising the negative log-likelihood over a grid (T = 0.5 ... 5.0, step 0.05), with
p_T proportional to p^(1/T) (exact temperature scaling of the logits up to a constant). Reported on the test set, task
mean as in the benchmark: Brier score (against the soft target), ECE with 10 equal-mass bins, accuracy (unchanged by T),
and the same for the uniform guess. Gold, options and probability handling as in stats/paired_bootstrap.py extract_s1.

    python3 -I e5/temp_scale_s1.py stats/gpu1/req/s1_all.jsonl stats/gpu1/ext/s1arena_data stats/gpu1/ext/s1arena_code \
        results_gpu/s1 audit_r1/s1arena_contamination.json e5/out/temp_scale_s1.json
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

req_p, data_p, code_p, res_p, contam_p, out_p = sys.argv[1:7]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "stats"))
sys.path.insert(0, str(Path(code_p).resolve()))
import pyarrow.parquet as pq  # noqa: E402
from paired_bootstrap import load_mod, stream  # noqa: E402
from s1arena import metrics  # noqa: E402
from s1arena.schema import Gold  # noqa: E402

ad = load_mod("s1_adapter", EXP / "s1arena" / "adapter.py")
contam = json.load(open(contam_p))
unseen = {t for t, v in contam.items() if v["class"] == "unseen"}
gold = {}
for dom in ad.NON_AGENTIC:
    for f in sorted(Path(data_p, dom).glob("test-*.parquet")):
        t = pq.read_table(f, columns=["id", "gold"]).to_pydict()
        gold.update(zip(t["id"], t["gold"]))
qs, req_task = [], {}
for r in stream(req_p):
    task = r["meta"]["task"]
    if task not in unseen:
        continue
    req_task[r["id"]] = task
    for name, g in json.loads(gold[r["id"]]).items():
        q = r["questions"][name]
        opts = (["true", "false"] if q["type"] == "noul" else
                [str(i) for i in range(len(q["criteria"]))] if q["type"] == "score" else list(q["criteria"]))
        G = Gold(**g)
        qs.append((r["id"], name, q, opts, G.hard(), G.target(opts)))
del gold
rng = random.Random(0)
by_task = defaultdict(list)
for rid, t in req_task.items():
    by_task[t].append(rid)
calib = set()
for t, ids in by_task.items():
    ids = sorted(ids); rng.shuffle(ids)
    calib.update(ids[:max(1, round(0.1 * len(ids)))])
TS = np.round(np.arange(0.5, 5.0001, 0.05), 2)


def ece_mass(conf, corr, bins=10):
    o = np.argsort(conf, kind="stable"); conf, corr = conf[o], corr[o]
    e = 0.0
    for b in np.array_split(np.arange(len(conf)), bins):
        if len(b):
            e += len(b) / len(conf) * abs(conf[b].mean() - corr[b].mean())
    return e


def evaluate(rows, T):
    """rows: list of (task, p vector, target vector, hard index); returns task-mean Brier, ECE, accuracy."""
    per = defaultdict(lambda: [[], [], []])
    for task, p, tg, h in rows:
        q = p ** (1 / T) if T != 1 else p
        q = q / q.sum()
        k = int(np.argmax(q))
        per[task][0].append(float(((q - tg) ** 2).sum())); per[task][1].append(float(q[k])); per[task][2].append(float(k == h))
    br = np.mean([np.mean(v[0]) for v in per.values()])
    ece = np.mean([ece_mass(np.array(v[1]), np.array(v[2])) for v in per.values()])
    acc = np.mean([np.mean(v[2]) for v in per.values()])
    return float(br), float(ece), float(acc)


out = {"protocol": __doc__.split("Protocol (fixed before running): ")[1].split("\n\n")[0].replace("\n", " "),
       "calibration_requests": len(calib), "test_requests": len(req_task) - len(calib), "unseen_tasks": len(by_task),
       "models": {}}
q_of = defaultdict(list)
for i, x in enumerate(qs):
    q_of[x[0]].append(i)
uni = []
for rid, name, q, opts, hard, tg in qs:
    if rid not in calib:
        uni.append((req_task[rid], np.full(len(opts), 1 / len(opts)), np.array([tg[o] for o in opts]), opts.index(hard)))
out["uniform"] = dict(zip(("brier", "ece10_mass", "acc"), evaluate(uni, 1.0)))
for m in ["crivo-17m", "crivo-32m", "crivo-68m", "crivo-150m", "crivo-400m", "crivo-1b", "nli-deberta-v3-large-zs2"]:
    cal, test = [], []
    for x in stream(Path(res_p) / f"{m}.jsonl"):
        if x["id"] not in req_task:
            continue
        ans = (x.get("response") or {}).get("answers") or {} if x.get("status") == "ok" else {}
        for i in q_of[x["id"]]:
            rid, name, q, opts, hard, tg = qs[i]
            tv = np.array([tg[o] for o in opts]); h = opts.index(hard)
            p = np.full(len(opts), 1 / len(opts))
            if name in ans:
                row = {"response": {"answers": {name: ad.to_s1_answers(ans[name], q)}}}
                probs, ok = metrics._answer(row, name, opts)
                if ok:
                    p = np.clip(np.array([probs[o] for o in opts], float), 1e-12, 1); p /= p.sum()
            (cal if rid in calib else test).append((req_task[rid], p, tv, h))
    nll = [sum(-np.log(max(((p ** (1 / T)) / (p ** (1 / T)).sum())[h], 1e-12)) for _, p, _, h in cal) for T in TS]
    T = float(TS[int(np.argmin(nll))])
    b0, e0, a0 = evaluate(test, 1.0); b1, e1, _ = evaluate(test, T)
    # per-task variant: one temperature per task, fitted on that task's own calibration requests only
    cal_t, test_t = defaultdict(list), defaultdict(list)
    for row in cal: cal_t[row[0]].append(row)
    for row in test: test_t[row[0]].append(row)
    adj, Ts = [], []
    for task, rows in test_t.items():
        cr = cal_t.get(task, [])
        nl = [sum(-np.log(max(((p ** (1 / t)) / (p ** (1 / t)).sum())[h], 1e-12)) for _, p, _, h in cr) for t in TS]
        tt = float(TS[int(np.argmin(nl))]) if cr else 1.0
        Ts.append(tt)
        for task_, p, tv, h in rows:
            q = p ** (1 / tt); q = q / q.sum(); adj.append((task_, q, tv, h))
    b2, e2, _ = evaluate(adj, 1.0)
    out["models"][m] = {"T": T, "test_brier_before": b0, "test_brier_after": b1, "test_ece_before": e0,
                        "test_ece_after": e1, "test_acc": a0, "per_task_brier_after": b2, "per_task_ece_after": e2,
                        "per_task_T_median": float(np.median(Ts)),
                        "calib_requests_per_task_median": float(np.median([len({r for r in calib if req_task[r] == t}) for t in by_task]))}
    print(f"{m:26s} T={T:.2f} Brier {b0:.3f}->{b1:.3f} per-task {b2:.3f} (uniform {out['uniform']['brier']:.3f}) ECE {e0:.3f}->{e1:.3f} per-task {e2:.3f}", flush=True)
json.dump(out, open(out_p, "w"), indent=1)
