"""GPU-5 reader-study comparisons (README §20; pre-registered 2026-11-26, before any GPU-5 run).

Seeds per arm (every eval dir must hold DONE):
    P        GPU-2 s0-s2 + GPU-5 s3, s4          Jcomp     GPU-3 s0-s2 + GPU-5 s3, s4
    Praw     GPU-3 s0, GPU-4 s1-s2, GPU-5 s3, s4  JrawComp  GPU-4 s0-s2 + GPU-5 s3, s4
    Jfresh   GPU-5 s0-s2                          J, Jsteps GPU-2 s0-s2 (reference rows)
    second size (session B, --gpu5b): J<size>, Jcomp<size>, P<size>, s0-s2, size = 150 or 68
Metrics (gpu4/compare.py metrics + E4 flips when present): pub15 skill (headline), S1-60 accuracy, BTZSC-500 macro-F1
(primary); ECE / Brier / unseen subsets / flips (secondary). Every contrast = Welch 95% CI over seeds
(Welch-Satterthwaite df; gpu4/compare.welch_lin).

A. J-FRESH GATE (primary of §20): P - Jfresh on pub15 skill, with all P seeds present (5 after GPU-5).
   verdict  SURVIVES      CI entirely above 0
            REVERSED      CI entirely below 0
            CLOSED        CI contains 0 and the point estimate <= half of P - Jcomp (same seeds of P)
            INCONCLUSIVE  CI contains 0 and the point estimate > half of P - Jcomp
            NO_GAP        CI contains 0 and P - Jcomp (same P seeds) is itself <= 0: the repetition-control result did not
                          replicate at n = 5; reported as such (no per-option claim at matched compute)
   S1-60 and BTZSC-500 get the same reading and are reported beside it; the headline follows pub15 skill.
   Descriptive: Jfresh - Jcomp (repetition vs fresh rows at equal steps), Jfresh - J, closure = (Jfresh - Jcomp)/(P - Jcomp).
B. 2x2 at n = 5 per cell: C1 Praw - JrawComp, C2 P - Praw, C3 Jcomp - JrawComp, C4 interaction, ref P - Jcomp; the
   pre-registered n = 3 values (GPU-4) are printed beside them.
C. Second size (if --gpu5b): P<s> - Jcomp<s> (primary at that size), P<s> - J<s>, Jcomp<s> - J<s>, and the 32M
   counterparts for the table.

    python compare5.py --gpu2 results_gpu2 --gpu3 results_gpu3 --gpu4 results_gpu4 --gpu5 results_gpu5 [--gpu5b results_gpu5b] \
        --out results_gpu5/compare5.json > results_gpu5/compare5.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpu4"))
import compare as C4  # noqa: E402  (gpu4/compare.py: metrics, welch_lin)
C4.S1_CLASS = json.load(open(HERE.parent / "audit_r1" / "s1arena_contamination.json"))   # revision 1: 143 unseen tasks (substring-fixed audit)

PRIMARY = ["pub15_skill", "s1_acc", "btzsc_all_f1"]
SECOND = ["pub15_ece", "pub15_brier", "s1_brier", "s1_unseen_acc", "btzsc_unseen_f1", "flip_perm", "flip_yn"]
ALL = PRIMARY + SECOND


def metrics(ev: Path):
    m = C4.metrics(ev)
    f = ev / "e4" / "flips.json"
    if f.exists():
        x = json.load(open(f))
        m["flip_perm"] = float(np.mean([x[v]["flip_rate"] for v in ("perm1", "perm2", "perm3") if v in x]))
        m["flip_yn"] = x.get("yn", {}).get("flip_rate")
    else:
        m["flip_perm"] = m["flip_yn"] = None
    return m


def collect(src):
    runs = {arm: [r / "ev" / f"{arm}_s{s}" for r, s in v if r and (r / "ev" / f"{arm}_s{s}" / "DONE").exists()] for arm, v in src.items()}
    M = {arm: [metrics(d) for d in ds] for arm, ds in runs.items() if ds}
    vals = {k: {arm: [m[k] for m in ms] for arm, ms in M.items()} for k in ALL}
    return runs, M, vals


def summary(M):
    out = {}
    for arm, ms in M.items():
        out[arm] = {}
        for k in ALL:
            x = [m[k] for m in ms if m[k] is not None]
            out[arm][k] = {"mean": float(np.mean(x)) if x else None, "sd": float(np.std(x, ddof=1)) if len(x) > 1 else None,
                           "n": len(x), "values": [m[k] for m in ms]}
    return out


def fmt(v):
    return "n/a" if not v else f"{v['diff']:+.4f} [{v['welch_ci95'][0]:+.4f}, {v['welch_ci95'][1]:+.4f}] {v['verdict']} (df {v['df']:.1f})" \
        if v.get("df") else f"{v['diff']:+.4f} (no spread)"


def gate(vals, metric):
    pf = C4.welch_lin(vals[metric], {"P": 1, "Jfresh": -1})
    pc = C4.welch_lin(vals[metric], {"P": 1, "Jcomp": -1})
    if not pf or not pc:
        return {"verdict": "NOT AVAILABLE", "P_minus_Jfresh": pf, "P_minus_Jcomp": pc}
    lo, hi = pf["welch_ci95"]
    if lo > 0:
        v = "SURVIVES"
    elif hi < 0:
        v = "REVERSED"
    elif pc["diff"] <= 0:
        v = "NO_GAP"          # P - Jcomp itself is <= 0 at these seeds: there is no compute-matched gap to close
    elif pf["diff"] <= 0.5 * pc["diff"]:
        v = "CLOSED"
    else:
        v = "INCONCLUSIVE"
    jf = C4.welch_lin(vals[metric], {"Jfresh": 1, "Jcomp": -1})
    closure = (jf["diff"] / pc["diff"]) if (jf and pc and pc["diff"]) else None
    return {"verdict": v, "P_minus_Jfresh": pf, "P_minus_Jcomp": pc, "Jfresh_minus_Jcomp": jf,
            "Jfresh_minus_J": C4.welch_lin(vals[metric], {"Jfresh": 1, "J": -1}), "closure_of_gap": closure}


CONTRASTS = [
    ("C1_Praw_minus_JrawComp", "per-option - joint @ raw init       (Praw - JrawComp)", {"Praw": 1, "JrawComp": -1}),
    ("C2_P_minus_Praw", "reranker - raw @ per-option         (P - Praw)", {"P": 1, "Praw": -1}),
    ("C3_Jcomp_minus_JrawComp", "reranker - raw @ joint              (Jcomp - JrawComp)", {"Jcomp": 1, "JrawComp": -1}),
    ("C4_interaction", "interaction (P-Praw)-(Jcomp-JrawComp)", {"P": 1, "Praw": -1, "Jcomp": -1, "JrawComp": 1}),
    ("ref_P_minus_Jcomp", "per-option - joint @ reranker init (P - Jcomp)", {"P": 1, "Jcomp": -1}),
]


def main():
    ap = argparse.ArgumentParser()
    for k in ("gpu2", "gpu3", "gpu4", "gpu5"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--gpu5b"); ap.add_argument("--size", default=None, help="second size tag: 150 or 68 (default: auto)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g2, g3, g4, g5 = map(Path, (a.gpu2, a.gpu3, a.gpu4, a.gpu5))
    src = {"P": [(g2, 0), (g2, 1), (g2, 2), (g5, 3), (g5, 4)], "Jcomp": [(g3, 0), (g3, 1), (g3, 2), (g5, 3), (g5, 4)],
           "Praw": [(g3, 0), (g4, 1), (g4, 2), (g5, 3), (g5, 4)], "JrawComp": [(g4, 0), (g4, 1), (g4, 2), (g5, 3), (g5, 4)],
           "Jfresh": [(g5, 0), (g5, 1), (g5, 2)], "J": [(g2, 0), (g2, 1), (g2, 2)], "Jsteps": [(g2, 0), (g2, 1), (g2, 2)]}
    runs, M, vals = collect(src)
    src3 = {k: v[:3] for k, v in src.items()}
    _, _, vals3 = collect(src3)
    out = {"prereg": "README §20 (2026-11-26)", "seeds": {arm: [str(d.relative_to(d.parents[2])) for d in ds] for arm, ds in runs.items()},
           "arms": summary(M), "gate": {k: gate(vals, k) for k in PRIMARY}, "contrasts_n5": {}, "contrasts_n3": {}}
    for name, _, coef in CONTRASTS:
        out["contrasts_n5"][name] = {k: C4.welch_lin(vals[k], coef) for k in ALL}
        out["contrasts_n3"][name] = {k: C4.welch_lin(vals3[k], coef) for k in ALL}
    print("=== A. J-fresh gate (pre-registered, README §20): P - Jfresh, Welch 95% CI over seeds ===")
    for k in PRIMARY:
        g = out["gate"][k]
        print(f" {k:13s} {g['verdict']:13s} P-Jfresh {fmt(g.get('P_minus_Jfresh'))}")
        print(f" {'':13s} {'':13s} P-Jcomp  {fmt(g.get('P_minus_Jcomp'))}   Jfresh-Jcomp {fmt(g.get('Jfresh_minus_Jcomp'))}"
              + (f"   closure {g['closure_of_gap']:+.2f}" if g.get("closure_of_gap") is not None else ""))
    print(f" HEADLINE (pub15 skill): {out['gate']['pub15_skill']['verdict']}")
    print("=== arms (mean ± sd, n) ===")
    for arm in ("J", "Jsteps", "Jcomp", "Jfresh", "P", "JrawComp", "Praw"):
        if arm in out["arms"]:
            print(f" {arm:9s} " + "  ".join(f"{k} {c['mean']:.3f}±{(c['sd'] or 0):.3f} (n={c['n']})" for k in PRIMARY + ['flip_perm']
                                           if (c := out['arms'][arm][k])['mean'] is not None))
    print("=== B. 2x2 contrasts, n = 5 per cell (pre-registered n = 3 in brackets) ===")
    for name, label, _ in CONTRASTS:
        print(f" {label}")
        for k in PRIMARY:
            print(f"   {k:13s} n5: {fmt(out['contrasts_n5'][name][k])}\n   {'':13s} n3: {fmt(out['contrasts_n3'][name][k])}")
    if a.gpu5b:
        g5b = Path(a.gpu5b)
        size = a.size or ("150" if any(g5b.glob("ev/P150_s*")) else "68")
        sb = {f"J{size}": [(g5b, s) for s in range(3)], f"Jcomp{size}": [(g5b, s) for s in range(3)], f"P{size}": [(g5b, s) for s in range(3)],
              f"Jfresh{size}": [(g5b, s) for s in range(3)]}   # Jfresh<size> only if the author approved ADD_JFRESH=1
        runs_b, Mb, vals_b = collect(sb)
        out["second_size"] = {"size": size, "seeds": {arm: [str(d.relative_to(d.parents[2])) for d in ds] for arm, ds in runs_b.items()},
                              "arms": summary(Mb), "contrasts": {}}
        for nm, coef in ((f"P{size}-Jcomp{size}", {f"P{size}": 1, f"Jcomp{size}": -1}), (f"P{size}-J{size}", {f"P{size}": 1, f"J{size}": -1}),
                         (f"Jcomp{size}-J{size}", {f"Jcomp{size}": 1, f"J{size}": -1}), (f"P{size}-Jfresh{size}", {f"P{size}": 1, f"Jfresh{size}": -1})):
            out["second_size"]["contrasts"][nm] = {k: C4.welch_lin(vals_b[k], coef) for k in ALL}
        print(f"=== C. second size ({size}M), 3 seeds per arm ===")
        for arm, s in out["second_size"]["arms"].items():
            print(f" {arm:9s} " + "  ".join(f"{k} {c['mean']:.3f}±{(c['sd'] or 0):.3f} (n={c['n']})" for k in PRIMARY + ['flip_perm']
                                           if (c := s[k])['mean'] is not None))
        for nm, d in out["second_size"]["contrasts"].items():
            print(f" {nm}")
            for k in PRIMARY:
                print(f"   {k:13s} {fmt(d[k])}")
    tok = {}
    for arm, v in list(src.items()) + ([(k, v) for k, v in sb.items()] if a.gpu5b else []):
        for r, s in v:
            c = r / "ck" / f"{arm}_s{s}" / "config.json"
            if r in (g5, Path(a.gpu5b) if a.gpu5b else None) and c.exists():
                x = json.load(open(c)).get("decision", {})
                tok[f"{arm}_s{s}"] = {k: x.get(k) for k in ("step", "total_planned", "oom_skips", "oom_retry", "tokens_total",
                                                            "questions_total", "train_seconds")}
    out["training_runs"] = tok
    for k, v in tok.items():
        print("  run", k, v)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
