#!/usr/bin/env python3
"""LaTeX tables and number macros of the paper, generated from the data files in this repository only.

    python3 paper_artifacts/make_tables.py     # from the repository root; writes build/tables/*.tex (OUT_DIR overrides)

Inputs (read-only):
  board/di-index-20261020.json            Decision Index 0.4 board snapshot (official private scores)
  board/di-index-v0.3.2-20261020.json     archived edition 0.3.2 (v1 models)
  board/di-methodology-20261020.json      areas and gold weights
  stats/gpu1/{s1,btzsc,e4,e6}.json       E1/E2/E4/E6 runs with per-item paired bootstrap CIs
  stats/board_stats.json                 public-vs-private correlations (bootstrap over models)
  btzsc/{published,contamination}.json   published BTZSC baselines; contamination classes
  s1arena/contamination.json             S1-Arena task classes (v2 family)
  results_cpu/prumo/*.json               Prumo on S1-Arena / BTZSC / E4 (CPU, full runs)
  results_gpu2/ev/<arm>_s<seed>/         A1/A2 grid, per-seed score files
No number in the generated tables is typed by hand, except the static training facts in tab_models
(layers/hidden, teacher, cost), which come from the model cards.
"""
import json
import math
import re
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                       # repository root
REL = EXP / "board"                     # Decision Index board snapshots (2026-10-20)
OUT = Path(os.environ.get("OUT_DIR", EXP / "build" / "tables"))
OUT.mkdir(parents=True, exist_ok=True)

D04 = json.load(open(REL / "di-index-20261020.json"))
D032 = json.load(open(REL / "di-index-v0.3.2-20261020.json"))
METH = json.load(open(REL / "di-methodology-20261020.json"))
AREAS = [a for a in METH["index"]["areas"] if a.get("weight")]
NGROUPS = max(m["v03"]["rank_tie"] for m in D04["models"] if m.get("v03") and m["v03"].get("rank_tie"))
S1 = json.load(open(EXP / "stats/gpu1_r1/s1.json"))   # revision 1: unseen classes from the substring-fixed audit (exp/audit_r1)
BT = json.load(open(EXP / "stats/gpu1_r1/btzsc.json"))
E4 = json.load(open(EXP / "stats/gpu1/e4.json"))
E6 = json.load(open(EXP / "stats/gpu1/e6.json"))
BOARD = json.load(open(EXP / "stats/board_stats.json"))
PUB = json.load(open(EXP / "btzsc/published.json"))
S1C = json.load(open(EXP / "audit_r1/s1arena_contamination.json"))
BTC = json.load(open(EXP / "audit_r1/btzsc_contamination.json"))
CAL = json.load(open(EXP / "e5/out/calib.json"))

MACROS = {}


def mac(name, value):
    MACROS[name] = value


def model(engine, data=D04):
    return next(m for m in data["models"] if m["engine"] == engine)


def fmt(x, nd=2, bold=False, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return f"\\textbf{{{s}}}" if bold else s


def ci(c, nd=3, sign=False):
    f = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"[{f(c[0])}, {f(c[1])}]"


def params(p):
    if p is None:
        return "--"
    return f"{p / 1e9:.2f}B" if p >= 1e9 else f"{p / 1e6:.1f}M"


def esc(s):
    return s.replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")


_IV = re.compile(r"\[([+\-]?\d[^\[\]]*,\s*[+\-]?\d[^\[\]]*)\]")
_MINUS = re.compile(r"(?<![A-Za-z0-9\\}\-])-(?=\.?\d)")


def typeset(text):
    """Round 3: unbreakable intervals (\\mbox{[a, b]}) and a true minus sign (\\ensuremath{-}, valid in text and math)."""
    text = _IV.sub(lambda m: "\\mbox{[" + m.group(1) + "]}", text)
    return _MINUS.sub(lambda m: "\\ensuremath{-}", text)


def write(name, text):
    (OUT / name).write_text(typeset(text))
    print("wrote", OUT / name)


def private_skill(m, bid):
    b = m["benchmarks"].get(str(bid), {})
    x = b.get("private_eq")
    if x is None:
        return None
    r = b.get("random") or 0.0
    return max(0.0, min(1.0, (x - r) / (1 - r)))


def public_skill(m, bid):
    return m["benchmarks"].get(str(bid), {}).get("skill")


# ===================================================================== Decision Index 0.4 (Table: board)
GROUPS = [
    ("$\\leq$20M", ["crivo-17m", "bekko-v0-17m"]),
    ("32M", ["crivo-32m-v2"]),
    ("68M", ["crivo-68m", "mola-68m", "bekko-v0-68m"]),
    ("150M", ["crivo-150m-v2", "mola-150m", "dinah-1", "tasksource-decider-nano-v4"]),
    ("400M", ["crivo-400m", "amber-0.4b", "decisiontune-1.0", "bekko-v0-400m", "laya-1e28ac20"]),
    ("0.6--1B", ["crivo-1b", "onejev1.6-0.8b", "startlux-decision-v1.1-0.8b-instant", "decision-2.0-kai-0.6b"]),
    ("stock checkpoints served by their entrants (no own training)", ["jeff-uncapped", "harsha"]),
    ("no learned parameters", ["prumo", "zev-latest"]),
]


def find(e):
    try:
        return model(e)
    except StopIteration:
        return None


def row_main(m):
    v = m["v03"]
    lat = m.get("latency") or {}
    ours = m["engine"].startswith("crivo") or m["engine"] == "prumo"
    name = esc(m["name"]).replace(" System One v0", " v0").replace("Crivo-32M v2", "Crivo-32M").replace(
        "Crivo-150M v2", "Crivo-150M").replace("tasksource Decider nano v4 (150M)",
                                                                   "tasksource nano v4")
    if ours:
        name = f"\\textbf{{{name}}}"
    return " & ".join([
        name, params((m.get("meta") or {}).get("served_params")),
        fmt(v["v"], bold=ours), fmt(v["same_skills"]), fmt(v["new_domains"]), fmt(v["pub"]),
        (f"{lat['median']:.1f} / {lat['p95']:.1f}" if lat.get("p95") is not None else f"{lat['median']:.1f}") if lat.get("median") is not None else "--",
        str(v.get("rank_tie", "--")),
    ]) + " \\\\"


missing = []
lines = ["\\begin{tabular}{@{}llrrrrcr@{}}", "\\toprule",
         "Model & Params & \\textbf{Full 0.4} & Same skills $S$ & New domains $O$ & Public & Latency (ms) & Group \\\\",
         "\\midrule"]
for i, (g, engines) in enumerate(GROUPS):
    ms = [find(e) for e in engines]
    missing += [e for e, m in zip(engines, ms) if m is None]
    ms = [m for m in ms if m is not None]
    if not ms:
        continue
    if i:
        lines.append("\\midrule")
    lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{g}}}}} \\\\")
    for m in ms:
        lines.append(row_main(m))
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_di.tex", "\n".join(lines) + "\n")
if missing:
    print("WARNING: engines not in snapshot:", missing)

# archived 0.3.2 (v1 models)
lines = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
         "Model (0.3.2) & Full 0.3.2 & $S$ & $O$ & Public & Group \\\\", "\\midrule"]
for lab, e in [("Crivo-32M v1", "crivo-32m"), ("Crivo-150M v1", "crivo-150m")]:
    m = model(e, D032)
    v = m["v03"]
    lines.append(" & ".join([lab, fmt(v["v"]), fmt(v["same_skills"]), fmt(v["new_domains"]), fmt(v["pub"]),
                             str(v.get("rank_tie"))]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_v1_032.tex", "\n".join(lines) + "\n")

# frontier and the 68M claim (macros)
pts = sorted([(m["meta"]["served_params"], m["v03"]["v"], m) for m in D04["models"]
              if (m.get("meta") or {}).get("served_params") and m.get("v03") and m["v03"].get("v") is not None],
             key=lambda t: t[0])
front, best = [], -1
for p, v, m in pts:
    if v > best:
        best = v
        front.append(m["engine"])
mac("NSized", len(pts))
mac("NFrontierCrivo", sum(1 for e in front if e.startswith("crivo")))
c68 = model("crivo-68m")["v03"]["v"]
first_above = min((p, m["name"], v) for p, v, m in pts if not m["engine"].startswith("crivo") and v > c68)
mac("FirstAboveSixtyEightParams", f"{first_above[0] / 1e6:.1f}M")
mac("FirstAboveSixtyEightName", first_above[1])
mac("NGroups", NGROUPS)
mac("NModels", len(D04["models"]))
small = [m for p, v, m in pts if p <= 420e6]
mac("NSmall", len(small))
mac("NSmallCrivo", sum(1 for m in small if m["engine"].startswith("crivo")))
mac("BoardMaxFull", f"{max(m['v03']['v'] for m in D04['models'] if m.get('v03') and m['v03'].get('v') is not None):.2f}")
# The board maps private scores "onto the public scale with untuned stock models" (methodology JSON) and does not
# document the mapping further. Across the snapshot, the mapped field v03.eq.S is an affine function of the displayed
# same-skill score v03.same_skills; we fit it here so that the paper can state that r does not depend on the mapping.
_rows = [(m["v03"]["same_skills"], m["v03"]["eq"]["S"], m["v03"]["new_domains"], m["v03"]["eq"]["O"], m["v03"]["pub"])
         for m in D04["models"] if m.get("v03") and m["v03"].get("eq") and m["v03"].get("same_skills") is not None
         and m["v03"].get("pub") is not None]


def _fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))


_b, _a, _dev = _fit([r[0] for r in _rows], [r[1] for r in _rows])
mac("MapSSlope", f"{_b:.3f}")
mac("MapSIntercept", f"{_a:.2f}")
mac("MapSMaxDev", f"{_dev:.3f}")
_b, _a, _dev = _fit([r[2] for r in _rows], [r[3] for r in _rows])
mac("MapOSlope", f"{_b:.3f}")
mac("MapOIntercept", f"{_a:.2f}")
mac("MapOMaxDev", f"{_dev:.3f}")
mac("MapN", len(_rows))
for lab, e in [("Seventeen", "crivo-17m"), ("ThirtyTwo", "crivo-32m-v2"), ("SixtyEight", "crivo-68m"),
               ("OneFifty", "crivo-150m-v2"), ("FourHundred", "crivo-400m"), ("OneB", "crivo-1b"), ("Prumo", "prumo")]:
    v = model(e)["v03"]
    mac(f"Full{lab}", f"{v['v']:.2f}")
    mac(f"SS{lab}", f"{v['same_skills']:.2f}")
    mac(f"ND{lab}", f"{v['new_domains']:.2f}")
    mac(f"Pub{lab}", f"{v['pub']:.2f}")

# board correlations
a = BOARD["all"]["pub_vs_same_skills"]
mac("RPubSS", f"{a['pearson']:.3f}")
mac("RPubSSci", ci(a["pearson_ci95"]))
mac("RhoPubSS", f"{a['spearman']:.3f}")
mac("RhoPubSSci", ci(a["spearman_ci95"]))
pl = BOARD["partial_logparams"]["pub_vs_same_skills"]
mac("RPartial", f"{pl['partial_pearson']:.3f}")
mac("RPartialci", ci(pl["partial_pearson_ci95"]))
bk = BOARD["buckets"]
rs = [bk[b]["pub_vs_same_skills"]["pearson"] for b in bk]
mac("RBucketMin", f"{min(rs):.2f}")
mac("RBucketMax", f"{max(rs):.2f}")
mac("NBuckets", len(rs))
v12 = BOARD["crivo_v1_vs_v2"]["150M"]
mac("VOneTwoDiff", f"{v12['mean_diff']:+.3f}")
mac("VOneTwoDiffci", ci(v12["mean_diff_ci95"], sign=True))
mac("VOneTwoWilcoxon", f"{v12['wilcoxon_p']:.2f}")
mac("VOneTwoDown", v12["down"])
mac("VOneTwoUp", v12["up"])
mac("VOneTwoN", v12["n_benchmarks"])

# ===================================================================== S1-Arena (E2)
S1SYS = [
    ("Crivo-17M", "crivo-17m", 16.9e6, True), ("Crivo-32M", "crivo-32m", 32.0e6, True),
    ("Crivo-68M", "crivo-68m", 68.4e6, True), ("Crivo-150M", "crivo-150m", 149.6e6, True),
    ("Crivo-400M", "crivo-400m", 395.8e6, True), ("Crivo-1B", "crivo-1b", 1031.3e6, True),
    ("Crivo-150M v1", "crivo-150m-v1", 149.6e6, True),
    ("DeBERTa-v3-large zs-v2", "nli-deberta-v3-large-zs2", 435e6, False),
    ("BART-large-MNLI", "nli-bart-large-mnli", 407e6, False),
    ("Qwen3-0.6B (letter)", "letter-qwen3-0.6b", 596e6, False),
    ("Gemma-3-1B-it (letter)", "letter-gemma-3-1b", 1000e6, False),
    ("Ettin-32M reranker (untrained)", "reranker-32m-raw", 32e6, False),
    ("Uniform", "uniform", None, False),
]
# revision 1 (GPU-5, blocks 3-5): same-interface comparators and best-case baselines, if their stats exist
# (gpu5/tables5.py writes stats/gpu5/{s1,btzsc}.json in the paired_bootstrap format, with every system of GPU-1 too)
G5S = EXP / "stats/gpu5"
NEW_S1 = [("Bekko v0 17M$^{b}$", "bekko-17m", 16.9e6), ("Bekko v0 68M$^{b}$", "bekko-68m", 68.4e6),
          ("Bekko v0 400M$^{b}$", "bekko-400m", 395.8e6), ("Dinah-1", "dinah-1", 149.6e6),
          ("GLiClass-instruct base", "gliclass-instruct-base", 186.5e6), ("GLiClass-instruct large", "gliclass-instruct-large", 438.7e6),
          ("ModernBERT-Large-Instruct", "mbi-large", 395.9e6), ("UniMC ALBERT (en)$^{a}$", "unimc-235m", 235e6),
          ("DeBERTa-v3-large zs-v2, windows", "nli-deberta-v3-large-zs2-win", 435e6),
          ("BART-large-MNLI, windows", "nli-bart-large-mnli-win", 407e6),
          ("Gemma-3-1B-it (chat, 2 orders)", "chat-gemma-3-1b-k2", 1000e6),
          ("Qwen3-0.6B (chat, 2 orders)", "chat-qwen3-0.6b-k2", 596e6)]
if (G5S / "s1.json").exists():
    S1 = json.load(open(G5S / "s1.json"))
    _have = set(S1["item_mode"]["all"]["macro"]["own"])
    _at = next(i for i, x in enumerate(S1SYS) if x[1] == "uniform")
    S1SYS[_at:_at] = [(lab, key, p_, False) for lab, key, p_ in NEW_S1 if key in _have]
if (G5S / "btzsc.json").exists():
    BT = json.load(open(G5S / "btzsc.json"))
REF = "nli-deberta-v3-large-zs2"


def pair(lst, a, b):
    for p in lst:
        if p["a"] == a and p["b"] == b:
            return p
        if p["a"] == b and p["b"] == a:
            q = dict(p)
            q["diff"] = -p["diff"]
            q["ci95"] = [-p["ci95"][1], -p["ci95"][0]]
            return q
    return None


_NG = S1["item_mode"]["n_groups"]   # revision 1 (R5.4): unseen first, counts from the data
lines = ["\\begin{tabular}{@{}lrlrlll@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{Task-mean accuracy} & \\multicolumn{2}{c}{$\\Delta$ vs DeBERTa zs-v2 [task CI]} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(l){6-7}",
         f"System & Params & Unseen ({_NG['unseen']}) [item CI] & Seen ({_NG['seen']}) & All ({_NG['all']}) [item CI] & Unseen tasks & All tasks \\\\", "\\midrule"]
for i, (lab, key, p, ours) in enumerate(S1SYS):
    if lab == "DeBERTa-v3-large zs-v2":
        lines.append("\\midrule")
    cells = [f"\\textbf{{{lab}}}" if ours else lab, params(p)]
    o = S1["item_mode"]["unseen"]["macro"]["own"][key]
    cells.append(f"{o['value']:.3f} {ci(o['ci95'])}")
    cells.append(f"{S1['item_mode']['seen']['macro']['own'][key]['value']:.3f}")
    o = S1["item_mode"]["all"]["macro"]["own"][key]
    cells.append(f"{o['value']:.3f} {ci(o['ci95'])}")
    for sub in ("unseen", "all"):
        if key == REF or not ours:
            cells.append("--")
            continue
        pi = pair(S1["item_mode"][sub]["macro"]["pairs"], key, REF)
        pt = pair(S1["score_mode"][sub]["accuracy"]["pairs"], key, REF)
        star = ("$^\\ast$" if pi["ci95"][0] > 0 or pi["ci95"][1] < 0 else "") + \
               ("$^\\dagger$" if pt["ci95"][0] > 0 or pt["ci95"][1] < 0 else "")
        cells.append(f"{pi['diff']:+.3f}{star} {ci(pt['ci95'], sign=True)}")
    lines.append(" & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_s1.tex", "\n".join(lines) + "\n")


def s1v(key, sub="all"):
    return S1["item_mode"][sub]["macro"]["own"][key]


for lab, key in [("Seventeen", "crivo-17m"), ("ThirtyTwo", "crivo-32m"), ("SixtyEight", "crivo-68m"),
                 ("OneFifty", "crivo-150m"), ("FourHundred", "crivo-400m"), ("OneB", "crivo-1b"),
                 ("Deberta", REF), ("Qwen", "letter-qwen3-0.6b"), ("Gemma", "letter-gemma-3-1b"),
                 ("Bart", "nli-bart-large-mnli"), ("Ettin", "reranker-32m-raw"), ("Uniform", "uniform")]:
    mac(f"SOne{lab}", f"{s1v(key)['value']:.3f}")
    mac(f"SOneU{lab}", f"{s1v(key, 'unseen')['value']:.3f}")
    if key.startswith("crivo"):
        for sub, tag in (("all", ""), ("unseen", "U")):
            pi = pair(S1["item_mode"][sub]["macro"]["pairs"], key, REF)
            pt = pair(S1["score_mode"][sub]["accuracy"]["pairs"], key, REF)
            mac(f"SOneD{tag}{lab}", f"{pi['diff']:+.3f}")
            mac(f"SOneD{tag}{lab}item", ci(pi["ci95"], sign=True))
            mac(f"SOneD{tag}{lab}task", ci(pt["ci95"], sign=True))
for lab, key in [("Qwen", "letter-qwen3-0.6b")]:
    for sub, tag in (("all", ""), ("unseen", "U")):
        pi = pair(S1["item_mode"][sub]["macro"]["pairs"], "crivo-1b", key)
        pt = pair(S1["score_mode"][sub]["accuracy"]["pairs"], "crivo-1b", key)
        mac(f"SOneD{tag}OneBvs{lab}", f"{pi['diff']:+.3f}")
        mac(f"SOneD{tag}OneBvs{lab}item", ci(pi["ci95"], sign=True))
        mac(f"SOneD{tag}OneBvs{lab}task", ci(pt["ci95"], sign=True))
# question-pooled view on unseen tasks (not the benchmark statistic), item CI
for lab, key in [("Seventeen", "crivo-17m"), ("ThirtyTwo", "crivo-32m"), ("SixtyEight", "crivo-68m"),
                 ("OneFifty", "crivo-150m"), ("FourHundred", "crivo-400m"), ("OneB", "crivo-1b")]:
    pp = pair(S1["item_mode"]["unseen"]["pooled"]["pairs"], key, REF)
    mac(f"SOneDUPooled{lab}", f"{pp['diff']:+.3f}")
    mac(f"SOneDUPooled{lab}ci", ci(pp["ci95"], sign=True))
    pt = pair(S1["score_mode"]["unseen"]["accuracy"]["pairs"], key, REF)
    a_better = pt["tasks_a_better"] if pt.get("a") == key else pt["tasks_b_better"]
    b_better = pt["tasks_b_better"] if pt.get("a") == key else pt["tasks_a_better"]
    mac(f"SOneWinU{lab}", f"{a_better}")
    mac(f"SOneLossU{lab}", f"{b_better}")
# Holm adjustment over the 12 Crivo(v2)-vs-DeBERTa comparisons (6 models x all/unseen), task-level bootstrap p-values
# (two-sided, B = 2,000; p = 0 is reported as p < 1/B). Item-level p-values are adjusted the same way.
HOLM = {}
for mode, field in (("task", ("score_mode", "accuracy")), ("item", ("item_mode", "macro"))):
    tests = []
    for lab, key in [("Seventeen", "crivo-17m"), ("ThirtyTwo", "crivo-32m"), ("SixtyEight", "crivo-68m"),
                     ("OneFifty", "crivo-150m"), ("FourHundred", "crivo-400m"), ("OneB", "crivo-1b")]:
        for sub, tag in (("all", ""), ("unseen", "U")):
            pr = pair(S1[field[0]][sub][field[1]]["pairs"], key, REF)
            tests.append((max(pr["p_boot_two_sided"], 1 / 2000), f"{tag}{lab}"))
    tests.sort()
    m_, run = len(tests), 0.0
    for i, (pv, name) in enumerate(tests):
        run = max(run, min(1.0, (m_ - i) * pv))
        HOLM[(mode, name)] = (pv, run)
for (mode, name), (pv, adj) in HOLM.items():
    t = "Task" if mode == "task" else "Item"
    mac(f"Holm{t}{name}", "$<$0.01" if adj < 0.01 else f"{adj:.2f}")
    mac(f"Raw{t}{name}", "$<$0.001" if pv < 0.001 else f"{pv:.3f}")
mac("HolmNTaskSig", sum(1 for (mo, _), (_, adj) in HOLM.items() if mo == "task" and adj < 0.05))
mac("HolmNItemSig", sum(1 for (mo, _), (_, adj) in HOLM.items() if mo == "item" and adj < 0.05))
# Crivo-150M v1 vs v2 on S1-Arena (external corroboration of the private-test drop)
for sub, tag in (("all", ""), ("unseen", "U")):
    pi = pair(S1["item_mode"][sub]["macro"]["pairs"], "crivo-150m", "crivo-150m-v1")
    pt = pair(S1["score_mode"][sub]["accuracy"]["pairs"], "crivo-150m", "crivo-150m-v1")
    mac(f"SOneVTwoMinusVOne{tag}", f"{pi['diff']:+.3f}")
    mac(f"SOneVTwoMinusVOne{tag}item", ci(pi["ci95"], sign=True))
    mac(f"SOneVTwoMinusVOne{tag}task", ci(pt["ci95"], sign=True))
    mac(f"SOneOneFiftyVOne{tag}", f"{s1v('crivo-150m-v1', sub)['value']:.3f}")
    mac(f"SOneOneFiftyVTwo{tag}", f"{s1v('crivo-150m', sub)['value']:.3f}")
mac("SOneUnansweredCrivo", S1["unanswered_questions"]["crivo-17m"])
mac("SOneUnansweredDeberta", S1["unanswered_questions"]["nli-deberta-v3-large-zs2"])
mac("SOneNTasks", S1["n_tasks"]["all"])
mac("SOneNUnseen", S1["n_tasks"]["unseen"])
mac("SOneNSeen", S1["n_tasks"]["seen"])

# Prumo on S1 (CPU run; no CIs)
ps1 = json.load(open(EXP / "results_cpu/prumo/s1.score.json"))
un = [v["accuracy"] for t, v in ps1["tasks"].items() if S1C.get(t, {}).get("class") == "unseen"]
mac("SOnePrumo", f"{ps1['summary']['accuracy']:.3f}")
mac("SOneUPrumo", f"{sum(un) / len(un):.3f}")
pbt = json.load(open(EXP / "results_cpu/prumo/btzsc.score.json"))
mac("BTPrumo", f"{pbt['summary']['overall_macro_f1']:.3f}")

# S1 contamination table by domain
dom = {}
for t, v in S1C.items():
    d = dom.setdefault(v["domain"], {"unseen": 0, "seen-train-split": 0, "seen-test-overlap": 0, "n": 0, "nu": 0})
    dom[v["domain"]][v["class"]] += 1
    dom[v["domain"]]["n"] += v["n"]
    if v["class"] == "unseen":
        dom[v["domain"]]["nu"] += v["n"]

# ===================================================================== BTZSC (E1)
BTSYS = [
    ("Crivo-17M", "crivo-17m", 16.9e6), ("Crivo-32M", "crivo-32m", 32.0e6), ("Crivo-68M", "crivo-68m", 68.4e6),
    ("Crivo-150M", "crivo-150m", 149.6e6), ("Crivo-400M", "crivo-400m", 395.8e6), ("Crivo-1B", "crivo-1b", 1031.3e6),
]
BTBASE = [("Qwen3-0.6B (letter)", "letter-qwen3-0.6b", 596e6), ("Gemma-3-1B-it (letter)", "letter-gemma-3-1b", 1000e6),
          ("Ettin-32M reranker (untrained)", "reranker-32m-raw", 32e6)]
BTSUP = [("DeBERTa-v3-large zs-v2$^\\S$", "nli-deberta-v3-large-zs2", 435e6),
         ("ModernBERT-large zs-v2$^\\S$", "nli-modernbert-large-zs2", 395e6)]
# revision 1: paired item-bootstrap differences between same-size systems (stats/gpu5, paired_bootstrap format)
def _pair(D, sub, a, b):
    for x in D["item_mode"][sub]["macro"]["pairs"]:
        if x["a"] == a and x["b"] == b:
            return x["diff"], x["ci95"]
        if x["a"] == b and x["b"] == a:
            return -x["diff"], [-x["ci95"][1], -x["ci95"][0]]
    return None


CMPP = [("crivo-17m", "bekko-17m", "BekkoSeventeen"), ("crivo-68m", "bekko-68m", "BekkoSixtyEight"),
        ("crivo-400m", "bekko-400m", "BekkoFourHundred"), ("crivo-150m", "dinah-1", "DinahOne"),
        ("crivo-400m", "gliclass-instruct-large", "GliLarge"), ("crivo-400m", "mbi-large", "MbiLarge"),
        ("crivo-150m", "unimc-235m", "UniMC"),
        ("nli-deberta-v3-large-zs2-win", "nli-deberta-v3-large-zs2", "WinDeberta"),
        ("nli-bart-large-mnli-win", "nli-bart-large-mnli", "WinBart"), ("chat-gemma-3-1b-k2", "letter-gemma-3-1b", "ChatGemma"),
        ("chat-qwen3-0.6b-k2", "letter-qwen3-0.6b", "ChatQwen"), ("crivo-17m", "chat-qwen3-0.6b-k2", "QwenChatSeventeen"),
        ("crivo-32m", "chat-qwen3-0.6b-k2", "QwenChatThirtyTwo")]
for D_, subs_, tag in ((S1, ("unseen", "all"), "SOne"), (BT, ("unseen4", "all22"), "BT")):
    for sub_ in subs_:
        su = "U" if sub_.startswith("unseen") else ""
        for a_, b_, nm in CMPP:
            r_ = _pair(D_, sub_, a_, b_)
            if r_:
                mac(f"Cmp{tag}{su}{nm}", f"{r_[0]:+.3f}"); mac(f"Cmp{tag}{su}{nm}ci", f"[{r_[1][0]:+.3f}, {r_[1][1]:+.3f}]")
        for k_ in ("bekko-400m", "bekko-68m", "bekko-17m", "dinah-1", "chat-gemma-3-1b-k2", "nli-deberta-v3-large-zs2-win", "chat-qwen3-0.6b-k2"):
            if k_ in D_["item_mode"][sub_]["macro"]["own"]:
                nmk = "".join(w.capitalize() for w in k_.replace("400m", "FourHundred").replace("68m", "SixtyEight")
                              .replace("17m", "Seventeen").replace("dinah-1", "dinahOne").replace("3-1b-k2", "").replace("3-0.6b-k2", "").replace("-v3-large-zs2-win", "Win").split("-"))
                mac(f"Val{tag}{su}{nmk}", f"{D_['item_mode'][sub_]['macro']['own'][k_]['value']:.3f}")


if (G5S / "btzsc.json").exists():   # revision 1: GPU-5 comparators join the zero-shot baselines block
    _hb = set(BT["item_mode"]["unseen4"]["macro"]["own"])
    BTBASE += [(lab, key, p_) for lab, key, p_ in NEW_S1 if key in _hb]
U4 = BT["unseen4"]
PUBSEL = ["e5-mistral-7b-instruct", "Qwen3-Reranker-8B", "Qwen3-Embedding-8B", "gte-reranker-modernbert-base",
          "e5-base-v2", "Qwen3-Reranker-0.6B", "bart-large-mnli", "Qwen3-4B", "deberta-v3-large-nli",
          "ms-marco-MiniLM-L6-v2", "gemma-3-1b-it"]


def btv(key, sub):
    return BT["item_mode"][sub]["macro"]["own"][key]


lines = ["\\begin{tabular}{@{}lrlll@{}}", "\\toprule",
         "System & Params & Unseen-4 [item CI] & Seen-18 & All-22 \\\\", "\\midrule",
         "\\multicolumn{5}{@{}l}{\\textit{This work (seen-18 = training split seen)}} \\\\"]
for lab, key, p in BTSYS:
    lines.append(" & ".join([f"\\textbf{{{lab}}}", params(p), f"{btv(key, 'unseen4')['value']:.3f} {ci(btv(key, 'unseen4')['ci95'])}",
                             f"{btv(key, 'seen18')['value']:.3f}", f"{btv(key, 'all22')['value']:.3f}"]) + " \\\\")
lines += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Baselines run by us (same request files)}} \\\\"]
for lab, key, p in BTBASE:
    lines.append(" & ".join([lab, params(p), f"{btv(key, 'unseen4')['value']:.3f} {ci(btv(key, 'unseen4')['ci95'])}",
                             f"{btv(key, 'seen18')['value']:.3f}", f"{btv(key, 'all22')['value']:.3f}"]) + " \\\\")
lines += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Published BTZSC zero-shot baselines (no CI)}} \\\\"]
for k in PUBSEL:
    v = PUB[k]
    u = sum(v["by_dataset"][d] for d in U4) / 4
    s18 = [v["by_dataset"][d] for d in v["by_dataset"] if d not in U4]
    pp = v["params"]
    pp = params(pp) if isinstance(pp, (int, float)) else pp
    lines.append(" & ".join([esc(k), pp, f"{u:.3f}", f"{sum(s18) / len(s18):.3f}", f"{v['overall_macro_f1']:.3f}"]) + " \\\\")
lines += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Supervised upper reference (trained on all 22 datasets' train splits)}} \\\\"]
for lab, key, p in BTSUP:
    lines.append(" & ".join([lab, params(p), f"{btv(key, 'unseen4')['value']:.3f} {ci(btv(key, 'unseen4')['ci95'])}",
                             f"{btv(key, 'seen18')['value']:.3f}", f"{btv(key, 'all22')['value']:.3f}"]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_btzsc.tex", "\n".join(lines) + "\n")

bestpub = max(((sum(PUB[k]["by_dataset"][d] for d in U4) / 4, k) for k in PUB if PUB[k]["type"] != "base_encoder"))
mac("BTBestPubUnseen", f"{bestpub[0]:.3f}")
mac("BTBestPubName", bestpub[1])
for lab, key in [("Seventeen", "crivo-17m"), ("ThirtyTwo", "crivo-32m"), ("SixtyEight", "crivo-68m"),
                 ("OneFifty", "crivo-150m"), ("FourHundred", "crivo-400m"), ("OneB", "crivo-1b"),
                 ("Qwen", "letter-qwen3-0.6b"), ("Gemma", "letter-gemma-3-1b"), ("Ettin", "reranker-32m-raw"),
                 ("Deberta", "nli-deberta-v3-large-zs2"), ("Modernbert", "nli-modernbert-large-zs2")]:
    mac(f"BTU{lab}", f"{btv(key, 'unseen4')['value']:.3f}")
    mac(f"BTA{lab}", f"{btv(key, 'all22')['value']:.3f}")
p = pair(BT["item_mode"]["unseen4"]["macro"]["pairs"], "crivo-17m", "letter-qwen3-0.6b")
mac("BTDUSeventeenQwen", f"{p['diff']:+.3f}")
mac("BTDUSeventeenQwenci", ci(p["ci95"], sign=True))
cnt = {"unseen": 0, "seen-train-split": 0, "seen-test-overlap": 0}
for d, v in BTC.items():
    cnt[v["v2"]["class"]] += 1
mac("BTNUnseen", cnt["unseen"])
mac("BTNSeenSplit", cnt["seen-train-split"])
mac("BTNSeenOverlap", cnt["seen-test-overlap"])

# contamination summary table
lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
         "Benchmark (unit) & Unseen & Seen: split & Seen: overlap & Unseen items \\\\", "\\midrule"]
tot = {"unseen": 0, "seen-train-split": 0, "seen-test-overlap": 0, "n": 0, "nu": 0}
for d in sorted(dom):
    for k in tot:
        tot[k] += dom[d][k]
lines.append(f"S1-Arena (tasks) & {tot['unseen']} & {tot['seen-train-split']} & {tot['seen-test-overlap']} & "
             f"{tot['nu']:,} / {tot['n']:,} \\\\")
nu = sum(v["v2"]["test_items"] for v in BTC.values() if v["v2"]["class"] == "unseen")
na = sum(v["v2"]["test_items"] for v in BTC.values())
lines.append(f"BTZSC (datasets) & {cnt['unseen']} & {cnt['seen-train-split']} & {cnt['seen-test-overlap']} & {nu:,} / {na:,} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_contam.tex", "\n".join(lines) + "\n")
mac("SOneUnseenItems", f"{tot['nu']:,}")
mac("BTUnseenItems", f"{nu:,}")

# ===================================================================== E4 robustness
E4SYS = [("Crivo-17M", "crivo-17m"), ("Crivo-32M", "crivo-32m"), ("Crivo-68M", "crivo-68m"),
         ("Crivo-150M", "crivo-150m"), ("Crivo-400M", "crivo-400m"), ("Crivo-1B", "crivo-1b"),
         ("DeBERTa-v3-large zs-v2", "nli-deberta-v3-large-zs2"), ("Qwen3-0.6B (letter)", "letter-qwen3-0.6b"),
         ("Gemma-3-1B-it (letter)", "letter-gemma-3-1b"), ("Ettin-32M (untrained)", "reranker-32m-raw")]
CHF = json.load(open(EXP / "e4/chance_flips.json"))   # revision 1 (R5.6): flip rate of a same-accuracy guesser
lines = ["\\begin{tabular}{@{}llllll@{}}", "\\toprule",
         "System & Permutation & Same-acc. guess & Reversed & Yes/no swap & Unsupp. \\\\", "\\midrule"]
for lab, key in E4SYS:
    s = E4["systems"][key]
    fp = s["flip_perm_mean"]
    uns = s["errors"]["orig"]["unsupported"]
    lines.append(" & ".join([f"\\textbf{{{lab}}}" if key.startswith("crivo") else lab,
                             f"{fp['value']:.3f} {ci(fp['ci95'])}", f"{CHF[key]['flip_expected_same_accuracy']:.3f}",
                             f"{s['rev']['flip_rate']['value']:.3f}",
                             f"{s['yn']['flip_rate']['value']:.3f}", str(uns)]) + " \\\\")
    if key == "crivo-1b":
        lines.append("\\midrule")
lines.append("Prumo (rules) & 0.000 & -- & 0.000 & 0.000 & 0 \\\\")
_cr = [k for _, k in E4SYS if k.startswith("crivo")]
mac("FlipRatioMin", f"{min(CHF[k]['ratio'] for k in _cr):.2f}")
mac("FlipRatioMax", f"{max(CHF[k]['ratio'] for k in _cr):.2f}")
# revision 1 (R4.5, R1.5): requests DeBERTa reads whole (512 tokens), stats/fit512.py on the tokenizer census
F512 = json.load(open(EXP / "stats/fit512.json"))
mac("FitReq", f"{F512['requests_fit']:,}"); mac("FitReqShare", f"{100 * F512['requests_fit'] / F512['requests']:.0f}")
mac("FitTruncShare", f"{100 - 100 * F512['requests_fit'] / F512['requests']:.0f}")
mac("FitNTasksU", str(F512["unseen"]["tasks"]))
for key, lab in (("crivo-17m", "Seventeen"), ("crivo-68m", "SixtyEight"), ("crivo-150m", "OneFifty")):
    _r = F512["unseen"]["systems"][key]
    mac(f"FitUD{lab}", f"{_r['diff']:+.3f}"); mac(f"FitUD{lab}ci", ci(_r["item_ci95"], sign=True)); mac(f"FitUD{lab}tci", ci(_r["task_ci95"], sign=True))
# revision 1 (R4.6): averaging the joint models' probabilities over option orders (e4/order_avg.py, existing E4 outputs)
OAV = json.load(open(EXP / "e4/order_avg.json"))
_dacc = [OAV[k][f"acc_{x}"] - OAV[k]["acc_k1"] for k in _cr for x in ("k2", "k4")]
mac("OavAccDeltaMin", f"{min(_dacc):+.3f}"); mac("OavAccDeltaMax", f"{max(_dacc):+.3f}")
mac("OavFlipOneMin", f"{100 * min(OAV[k]['flip_k1'] for k in _cr):.0f}"); mac("OavFlipOneMax", f"{100 * max(OAV[k]['flip_k1'] for k in _cr):.0f}")
mac("OavFlipTwoMin", f"{100 * min(OAV[k]['flip_k2'] for k in _cr):.0f}"); mac("OavFlipTwoMax", f"{100 * max(OAV[k]['flip_k2'] for k in _cr):.0f}")
mac("OavN", f"{OAV['crivo-17m']['questions']:,}")
mac("FlipRatioQwen", f"{CHF['letter-qwen3-0.6b']['ratio']:.2f}")
mac("FlipRatioGemma", f"{CHF['letter-gemma-3-1b']['ratio']:.2f}")
mac("FlipRevMin", f"{min(E4['systems'][k]['rev']['flip_rate']['value'] for k in _cr):.3f}")
mac("FlipRevMax", f"{max(E4['systems'][k]['rev']['flip_rate']['value'] for k in _cr):.3f}")
mac("FlipPermMin", f"{min(E4['systems'][k]['flip_perm_mean']['value'] for k in _cr):.3f}")
mac("FlipPermMax", f"{max(E4['systems'][k]['flip_perm_mean']['value'] for k in _cr):.3f}")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_flips.tex", "\n".join(lines) + "\n")
pf = json.load(open(EXP / "results_cpu/prumo/flips.json"))
assert all(abs(pf[v]["flip_rate"]) < 1e-12 for v in ("perm1", "perm2", "perm3", "rev", "yn") if v in pf), pf
for lab, key in [("Seventeen", "crivo-17m"), ("OneB", "crivo-1b"), ("Deberta", "nli-deberta-v3-large-zs2"),
                 ("Qwen", "letter-qwen3-0.6b"), ("Gemma", "letter-gemma-3-1b"), ("Ettin", "reranker-32m-raw")]:
    mac(f"Flip{lab}", f"{100 * E4['systems'][key]['flip_perm_mean']['value']:.0f}")
mac("EFourRequests", f"{E4['requests']:,}" if isinstance(E4.get("requests"), int) else "2,833")
mac("EFourQuestions", f"{E4['systems']['crivo-17m']['perm1']['questions']:,}")

# ===================================================================== calibration
CALSYS = [("Crivo-17M", "crivo-17m", "c17m"), ("Crivo-32M", "crivo-32m", "c32v2"), ("Crivo-68M", "crivo-68m", "c68m"),
          ("Crivo-150M", "crivo-150m", "c150v2"), ("Crivo-400M", "crivo-400m", "c400m"), ("Crivo-1B", "crivo-1b", "c1b"),
          ("DeBERTa zs-v2", "nli-deberta-v3-large-zs2", None), ("Qwen3-0.6B", "letter-qwen3-0.6b", None),
          ("Gemma-3-1B-it", "letter-gemma-3-1b", None), ("Uniform", "uniform", None)]
ENG = {"c17m": "crivo-17m", "c32v2": "crivo-32m-v2", "c68m": "crivo-68m", "c150v2": "crivo-150m-v2",
       "c400m": "crivo-400m", "c1b": "crivo-1b"}
lines = ["\\begin{tabular}{@{}lrrrrrrrrrr@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{Public suite} & \\multicolumn{3}{c}{S1-Arena} & \\multicolumn{3}{c}{BTZSC} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
         " & Board & \\multicolumn{3}{c}{ours, 35 benchmarks} & \\multicolumn{2}{c}{all 209} & unseen & all-22 & \\multicolumn{2}{c}{unseen-4} \\\\",
         "\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-9}\\cmidrule(l){10-11}",
         "System & ECE & ECE & Brier & AURC & ECE & Brier & Brier & ECE & ECE & Brier \\\\", "\\midrule"]
for lab, key, ck in CALSYS:
    board = model(ENG[ck])["calibration"]["ece"] if ck else None
    s_e = S1["item_mode"]["all"]["ece10"]["own"][key]["value"]
    s_b = S1["item_mode"]["all"]["brier"]["own"][key]["value"]
    s_bu = S1["item_mode"]["unseen"]["brier"]["own"][key]["value"]
    if key in BT["item_mode"]["all22"]["ece10"]["own"]:
        b_e = BT["item_mode"]["all22"]["ece10"]["own"][key]["value"]
        b_eu = BT["item_mode"]["unseen4"]["ece10"]["own"][key]["value"]
        b_bu = BT["item_mode"]["unseen4"]["brier"]["own"][key]["value"]
    else:
        b_e = b_eu = b_bu = None
    pub = CAL["overall"][ck]["bench"] if ck else {}
    lines.append(" & ".join([f"\\textbf{{{lab}}}" if key.startswith("crivo") else lab, fmt(board, 3),
                             fmt(pub.get("ece10"), 3), fmt(pub.get("brier"), 3), fmt(pub.get("aurc"), 3), fmt(s_e, 3),
                             fmt(s_b, 3), fmt(s_bu, 3), fmt(b_e, 3), fmt(b_eu, 3), fmt(b_bu, 3)]) + " \\\\")
    if key == "crivo-1b":
        lines.append("\\midrule")
        _p = CAL["overall"]["prumo"]["bench"]   # revision 1 (R3.2): Prumo's board ECE and public-suite calibration
        lines.append(" & ".join(["Prumo (rules)", fmt(model("prumo")["calibration"]["ece"], 3), fmt(_p["ece10"], 3),
                                 fmt(_p["brier"], 3), fmt(_p["aurc"], 3)] + ["--"] * 6) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_calib.tex", "\n".join(lines) + "\n")
mac("PubEceTenSeventeen", f"{CAL['overall']['c17m']['bench']['ece10']:.3f}")
mac("PubEceTenOneB", f"{CAL['overall']['c1b']['bench']['ece10']:.3f}")
_cr = ["crivo-17m", "crivo-32m", "crivo-68m", "crivo-150m", "crivo-400m", "crivo-1b"]
_bs = ["nli-deberta-v3-large-zs2", "nli-modernbert-large-zs2", "letter-qwen3-0.6b", "letter-gemma-3-1b", "reranker-32m-raw"]
_u4 = BT["item_mode"]["unseen4"]["ece10"]["own"]
mac("BTUEceCrivoMin", f"{min(_u4[k]['value'] for k in _cr):.3f}")
mac("BTUEceCrivoMax", f"{max(_u4[k]['value'] for k in _cr):.3f}")
mac("BTUEceBaseMin", f"{min(_u4[k]['value'] for k in _bs):.3f}")
mac("BTUEceQwen", f"{_u4['letter-qwen3-0.6b']['value']:.3f}")
mac("BTUEceDeberta", f"{_u4['nli-deberta-v3-large-zs2']['value']:.3f}")
mac("NBTUEceBelowBest", sum(1 for k in _cr if _u4[k]["value"] < min(_u4[b]["value"] for b in _bs)))
mac("BoardEceMin", f"{min(model(e)['calibration']['ece'] for e in ENG.values()):.3f}")
mac("BoardEceMax", f"{max(model(e)['calibration']['ece'] for e in ENG.values()):.3f}")
mac("BoardEcePrumo", f"{model('prumo')['calibration']['ece']:.3f}")
mac("SOneBrierUUniform", f"{S1['item_mode']['unseen']['brier']['own']['uniform']['value']:.3f}")
o = CAL["overall"]
mac("PubAurcSeventeen", f"{o['c17m']['bench']['aurc']:.2f}")
mac("PubAurcOneB", f"{o['c1b']['bench']['aurc']:.2f}")
mac("PubEceSeventeen", f"{o['c17m']['bench']['ece15']:.3f}")
mac("PubEceOneB", f"{o['c1b']['bench']['ece15']:.3f}")

# ===================================================================== E6 latency
# GPU-1 rows are valid only if they are in logs/e6_redo.log; the two first-pass GPU rows (32M read per option, Qwen3)
# are NOT shown. When GPU-3 results exist (G3, see the GPU-3 block below), the re-measured GPU per-option row and the
# same-subset CPU numbers are used instead and \haveGpuLat / \haveCpuLat switch the captions and text.
GPU = {g["name"]: g for g in E6["gpu"]}
CPU = {(c["name"], c["threads"]): c for c in E6["cpu"]}
G3 = Path(os.environ.get("GPU3_DIR", EXP / "results_gpu3"))   # expected GPU-3 layout: ev/<arm>_s<seed>/ (as GPU-2), e6gpu/summary.json, e6cpu/summary.json
FIRST_PASS_GPU = {"crivo-32m-peropt", "letter-qwen06"}


def _load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


E6G3 = _load(G3 / "e6gpu" / "summary.json")
# revision 1 (Fable review, R4.10/R5.6): the per-system CPU columns come from the GPU-5r CPU run, all 1,000 lat1000
# requests on one machine (AMD EPYC 7B12, 16 threads; common subset = requests every system answered); the GPU-3 run
# (first 80 requests, EPYC 7J13) is kept as a fallback only
E6C3 = _load(EXP / "results_cpu" / "e6cpu_r2" / "summary.json") or _load(G3 / "e6cpu" / "summary.json")


def g3_pick(summary, prefixes):
    """Mean over passes of the common-subset stats of the first system whose name starts with one of the prefixes."""
    if not summary:
        return None
    for pre in prefixes:
        hits = [v for n, v in summary["systems"].items() if n == pre or n.startswith(pre + ".")]
        if hits:
            out = {}
            for k in ("median_ms", "mean_ms", "p95_ms"):
                vals = [h["common_subset"].get(k) for h in hits if h["common_subset"].get(k) is not None]
                out[k] = sum(vals) / len(vals) if vals else None
            out["n"] = hits[0]["common_subset"].get("n")
            return out
    return None


LATSYS = [("Crivo-17M", "crivo-17m", "crivo-17m", ["crivo-17m"]),
          ("Crivo-32M", "crivo-32m", "crivo-32m-v2", ["crivo-32m-v2", "crivo-32m"]),
          ("Crivo-68M", "crivo-68m", "crivo-68m", ["crivo-68m"]),
          ("Crivo-150M", "crivo-150m", "crivo-150m-v2", ["crivo-150m"]),
          ("Crivo-400M", "crivo-400m", "crivo-400m", ["crivo-400m"]),
          ("Crivo-1B", "crivo-1b", "crivo-1b", ["crivo-1b"]),
          ("32M per option (P)", "crivo-32m-peropt", None, ["crivo-32m-per-option", "crivo-32m-v2-read-per-option", "P_s0"]),
          ("DeBERTa zs-v2", "nli-deberta", None, ["nli-deberta-v3-large-zs2", "nli-deberta"]),
          ("Ettin-32M untrained", "reranker-32m", None, ["reranker-32m"]),
          ("Prumo (rules)", "prumo", "prumo", [])]
# GPU-3 names (results_gpu3, 2026-10-21): GPU block crivo-32m-v2.{a,b}, P_s0-request-batched.{a,b} (per-option
# checkpoint P seed 0, all options of a request in shared batches, as on the CPU) and P_s0-per-question.{a,b};
# CPU block crivo-{17m,...,1b}, crivo-32m-per-option (= P_s0 request-batched), reranker-32m, nli-deberta-v3-large-zs2.
GPU_PO = ["P_s0-request-batched", "crivo-32m-v2-read-per-option"]
GPU_PO_Q = ["P_s0-per-question"]
HAVE_GPU_LAT = g3_pick(E6G3, GPU_PO) is not None and g3_pick(E6G3, ["crivo-32m-v2"]) is not None
HAVE_CPU_LAT = (E6C3 is not None and g3_pick(E6C3, ["nli-deberta-v3-large-zs2", "nli-deberta"]) is not None
                and g3_pick(E6C3, ["crivo-17m"]) is not None)


def thou(x):
    return "--" if x is None else f"{x:,.0f}"


def lat(d, k="median_ms"):
    return None if d is None else d.get(k)


if HAVE_CPU_LAT:   # GPU-3: same 80 requests for every system on one CPU; the old 1-thread column (other VM) is dropped
    lines = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
             " & \\multicolumn{3}{c}{A100 GPU, ms} & \\multicolumn{3}{c}{CPU, 16 threads, ms} & Board \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             "System & med. & mean & p95 & med. & mean & p95 & med. (ms) \\\\", "\\midrule"]
else:
    lines = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
             " & \\multicolumn{3}{c}{A100, ms} & \\multicolumn{2}{c}{CPU 16 thr., ms} & CPU 1 thr. & Board \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
             "System & med. & mean & p95 & med. & mean & med. (ms) & med. (ms) \\\\", "\\midrule"]
PAIRED = []   # round 3: the GPU-3 pair (Crivo-32M and P, alternating passes) is a block of its own
for lab, key, eng, g3names in LATSYS:
    if key == "crivo-32m-peropt" and HAVE_GPU_LAT and HAVE_CPU_LAT:
        PAIRED = [("Crivo-32M (joint)", g3_pick(E6G3, ["crivo-32m-v2"]), g3_pick(E6C3, ["crivo-32m-v2", "crivo-32m"])),
                  ("32M per-option (P)", g3_pick(E6G3, GPU_PO), g3_pick(E6C3, g3names))]
        continue
    g = GPU.get(key)
    if key in FIRST_PASS_GPU:
        g = None
    if key == "crivo-32m-peropt" and HAVE_GPU_LAT:
        g = g3_pick(E6G3, GPU_PO)
    c16, c1 = CPU.get((key, 16)), CPU.get((key, 1))
    if HAVE_CPU_LAT:   # never mix the old (different-subset) CPU runs with the same-subset GPU-3 runs
        c16 = g3_pick(E6C3, g3names) if g3names else None
    bl = (model(eng).get("latency") or {}).get("median") if eng else None
    if HAVE_CPU_LAT:
        cells = [lab, fmt(lat(g), 1), fmt(lat(g, "mean_ms"), 1), fmt(lat(g, "p95_ms"), 1),
                 fmt(lat(c16), 1), thou(lat(c16, "mean_ms")), thou(lat(c16, "p95_ms")), fmt(bl, 1)]
    else:
        cells = [lab, fmt(lat(g), 1), fmt(lat(g, "mean_ms"), 1), fmt(lat(g, "p95_ms"), 1),
                 fmt(lat(c16), 1), fmt(lat(c16, "mean_ms"), 0), fmt(lat(c1), 1), fmt(bl, 1)]
    lines.append(" & ".join(cells) + " \\\\")
if PAIRED:
    lines += ["\\midrule", "\\multicolumn{8}{@{}l}{\\textit{Paired GPU run: same A100, two alternating passes}} \\\\"]
    for lab, g, c16 in PAIRED:
        lines.append(" & ".join([lab, fmt(lat(g), 1), fmt(lat(g, "mean_ms"), 1), fmt(lat(g, "p95_ms"), 1),
                                 fmt(lat(c16), 1), thou(lat(c16, "mean_ms")), thou(lat(c16, "p95_ms")), "--"]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_latency.tex", "\n".join(lines) + "\n")
mac("GpuSeventeen", f"{GPU['crivo-17m']['median_ms']:.1f}")
mac("GpuOneB", f"{GPU['crivo-1b']['median_ms']:.1f}")
mac("GpuFourHundred", f"{GPU['crivo-400m']['median_ms']:.1f}")
mac("GpuDeberta", f"{GPU['nli-deberta']['median_ms']:.1f}")
mac("GpuDebertaMean", f"{GPU['nli-deberta']['mean_ms']:.1f}")
mac("GpuDebertaSkipped", f"{GPU['nli-deberta'].get('unsupported', 0)}")
mac("GpuSeventeenMean", f"{GPU['crivo-17m']['mean_ms']:.1f}")
mac("GpuSeventeenThroughput", f"{GPU['crivo-17m']['throughput_req_s']:.0f}")
mac("GpuDebertaThroughput", f"{GPU['nli-deberta']['throughput_req_s']:.1f}")
mac("CpuPrumo", f"{CPU[('prumo', 1)]['median_ms']:.1f}")
mac("CpuSeventeenOne", f"{CPU[('crivo-17m', 1)]['median_ms']:.1f}")
if HAVE_CPU_LAT:   # every CPU macro below then comes from the GPU-3 same-subset run (e6cpu/summary.json)
    _c17, _c150 = g3_pick(E6C3, ["crivo-17m"]), g3_pick(E6C3, ["crivo-150m"])
    _cd = g3_pick(E6C3, ["nli-deberta-v3-large-zs2", "nli-deberta"])
    _cj = g3_pick(E6C3, ["crivo-32m-v2", "crivo-32m"])
    _cp = g3_pick(E6C3, ["crivo-32m-per-option", "crivo-32m-v2-read-per-option", "P_s0"])
    _cr = g3_pick(E6C3, ["reranker-32m"])
    mac("CpuN", f"{_c17['n']}")
    mac("CpuModel", next(iter(E6C3["systems"].values())).get("cpu_model", "").replace(" 64-Core Processor", ""))
    mac("CpuNAll", "1,000")
    mac("CpuSkippedTotal", f"{sum(v.get('skipped_unsupported', 0) for v in E6C3['systems'].values())}")
    mac("CpuOneFifty", f"{_c150['median_ms']:.1f}")
    mac("CpuRerankerMedian", f"{_cr['median_ms']:.1f}")
    mac("CpuRerankerMean", thou(_cr['mean_ms']))
    mac("CpuFoldOneB", f"{g3_pick(E6C3, ['crivo-1b'])['median_ms'] / _c17['median_ms']:.0f}")
else:
    _c17 = CPU[('crivo-17m', 16)]
    _cd = CPU[('nli-deberta', 16)]
    _cj, _cp = CPU[('crivo-32m', 16)], CPU[('crivo-32m-peropt', 16)]
mac("CpuSeventeen", f"{_c17['median_ms']:.1f}")
mac("CpuSeventeenMean", f"{_c17['mean_ms']:.0f}")
mac("CpuDeberta", f"{_cd['median_ms']:.0f}")
mac("CpuDebertaMean", f"{_cd['mean_ms']:,.0f}")
mac("CpuDebertaRatio", f"{_cd['median_ms'] / _c17['median_ms']:.0f}")
mac("CpuJointMean", f"{_cj['mean_ms']:.0f}")
mac("CpuPeroptMean", f"{_cp['mean_ms']:,.0f}")
mac("CpuJointMedian", f"{_cj['median_ms']:.1f}")
mac("CpuPeroptMedian", f"{_cp['median_ms']:.1f}")
mac("CpuPeroptMedianRatio", f"{_cp['median_ms'] / _cj['median_ms']:.1f}")
mac("CpuPeroptMeanRatio", f"{_cp['mean_ms'] / _cj['mean_ms']:.0f}")
mac("CpuPeroptPNineFiveRatio", f"{_cp['p95_ms'] / _cj['p95_ms']:.0f}")

# ===================================================================== A1/A2 grid (per-seed)
G2 = EXP / "results_gpu2"
ARMS = [("J", "J (released reader)"), ("Jsteps", "J-steps (steps matched to P)"), ("P", "P (per-option)"),
        ("JnoBrier", "J without Brier"), ("JnoKD", "J without distillation"), ("Jraw", "J-raw (J from raw encoder)")]


def seed_metrics(ev):
    m = {}
    p = json.load(open(ev / "pub15.score.json"))["summary"]
    m["pub15_skill"] = p["mean_skill"]
    m["pub15_ece"] = p["ece_choice"]
    b = json.load(open(ev / "btzsc500.score.json"))
    m["btzsc_f1"] = b["summary"]["overall_macro_f1"]
    u = [b["by_dataset"][d]["macro_f1"] for d in U4]
    m["btzsc_unseen_f1"] = sum(u) / len(u)
    s = json.load(open(ev / "s1_60.score.json"))
    m["s1_acc"] = s["summary"]["accuracy"]
    m["s1_brier"] = s["summary"]["brier"]
    un = [v["accuracy"] for t, v in s["tasks"].items() if S1C.get(t, {}).get("class") == "unseen"]
    m["s1_unseen_acc"] = sum(un) / len(un)
    fp = ev / "e4" / "flips.json"   # GPU-4 runs have no E4 (flips): None
    if fp.exists():
        f = json.load(open(fp))
        m["flip_perm"] = sum(f[v]["flip_rate"] for v in ("perm1", "perm2", "perm3")) / 3
    else:
        m["flip_perm"] = None
    return m


SEEDS = {}
for a, _ in ARMS:
    SEEDS[a] = [seed_metrics(G2 / "ev" / f"{a}_s{s}") for s in range(3)]
# GPU-3 arms (results_gpu3/ev/, same file layout as GPU-2): Jcomp = J at P's optimizer steps, LR schedule and per-step
# token budget (3 seeds); Praw = P from the raw Ettin-32M encoder (1 seed). Added to the table/figure only if present.
jc_dirs = [G3 / "ev" / f"Jcomp_s{k}" for k in range(3)]
HAVE_JCOMP = all((d / "pub15.score.json").exists() and (d / "e4" / "flips.json").exists() for d in jc_dirs)
# GPU-4 (results_gpu4/ev/, README 18.y): the initialisation 2x2. Praw pools GPU-3 s0 with GPU-4 s1, s2; JrawComp =
# J-comp's flags from the raw Ettin-32M encoder (3 seeds). GPU-4 ran no E4, so their flips are None.
G4 = Path(os.environ.get("GPU4_DIR", EXP / "results_gpu4"))
pr_dirs = [G3 / "ev" / "Praw_s0", G4 / "ev" / "Praw_s1", G4 / "ev" / "Praw_s2"]
pr_dirs = [d for d in pr_dirs if (d / "pub15.score.json").exists()]
HAVE_PRAW = bool(pr_dirs)
jrc_dirs = [G4 / "ev" / f"JrawComp_s{k}" for k in range(3)]
HAVE_JRAWCOMP = all((d / "pub15.score.json").exists() for d in jrc_dirs)
HAVE_2X2 = HAVE_JCOMP and HAVE_JRAWCOMP and len(pr_dirs) == 3
if HAVE_JCOMP:
    SEEDS["Jcomp"] = [seed_metrics(d) for d in jc_dirs]
if HAVE_PRAW:
    SEEDS["Praw"] = [seed_metrics(d) for d in pr_dirs]
if HAVE_JRAWCOMP:
    SEEDS["JrawComp"] = [seed_metrics(d) for d in jrc_dirs]
# revision 1 (GPU-5, README 20): seeds 3-4 of the four 2x2 cells, J-fresh (3 seeds) and the 150M reader study
G5 = EXP / "results_gpu5"; G5B = EXP / "results_gpu5b"
for a_ in ("P", "Jcomp", "Praw", "JrawComp"):
    for k_ in (3, 4):
        d_ = G5 / "ev" / f"{a_}_s{k_}"
        if (d_ / "pub15.score.json").exists() and a_ in SEEDS:
            SEEDS[a_].append(seed_metrics(d_))
HAVE_JFRESH = all((G5 / "ev" / f"Jfresh_s{k}" / "pub15.score.json").exists() for k in range(3))
if HAVE_JFRESH:
    SEEDS["Jfresh"] = [seed_metrics(G5 / "ev" / f"Jfresh_s{k}") for k in range(3)]
    G5R = EXP / "results_gpu5r"   # GPU-5r (Fable review): J-fresh seeds 3-4; the recorded verdict uses seeds 0-2
    SEEDS_JF3 = list(SEEDS["Jfresh"])
    for k_ in (3, 4):
        if (G5R / "ev" / f"Jfresh_s{k_}" / "pub15.score.json").exists():
            SEEDS["Jfresh"].append(seed_metrics(G5R / "ev" / f"Jfresh_s{k_}"))
A150 = [("J150", "J (150M)"), ("Jcomp150", "J-comp (150M)"), ("Jfresh150", "J-fresh (150M)"), ("P150", "P (150M)")]
HAVE_150 = all((G5B / "ev" / f"{a}_s{k}" / "pub15.score.json").exists() for a, _ in A150 for k in range(3))
if HAVE_150:
    for a_, _ in A150:
        SEEDS[a_] = [seed_metrics(G5B / "ev" / f"{a_}_s{k}") for k in range(3)]
json.dump(SEEDS, open(OUT / "a1a2_seeds.json", "w"), indent=1)
TAB_ARMS = ARMS[:2] + ([("Jcomp", "J-comp (compute matched to P)")] if HAVE_JCOMP else []) + \
    ([("Jfresh", "J-fresh (P's steps, new rows)")] if HAVE_JFRESH else []) + ARMS[2:3] + \
    ([("JrawComp", "J-comp-raw (J-comp from raw encoder)")] if HAVE_JRAWCOMP else []) + \
    ([("Praw", "P-raw (P from raw encoder)" + ("" if len(pr_dirs) == 3 else "$^\\dagger$"))] if HAVE_PRAW else []) + \
    []   # revision 1: the objective/initialisation arms of the joint reader (no Brier, no KD, J-raw) are in tab_a2 (Appendix D)


def mean_sd(v):
    v = [x for x in v if x is not None]
    n = len(v)
    mu = sum(v) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (n - 1))
    return mu, sd


def welch(a, b):
    """Welch t 95% CI for mean(a) - mean(b)."""
    from scipy import stats as st
    a = [x for x in a if x is not None]; b = [x for x in b if x is not None]   # revision 1: GPU-5 seeds without E4
    ma, sa = mean_sd(a)
    mb, sb = mean_sd(b)
    na, nb = len(a), len(b)
    se2 = sa ** 2 / na + sb ** 2 / nb
    se = math.sqrt(se2)
    df = se2 ** 2 / ((sa ** 2 / na) ** 2 / (na - 1) + (sb ** 2 / nb) ** 2 / (nb - 1)) if se > 0 else 1e9
    t = st.t.ppf(0.975, df) if se > 0 else 0.0
    d = ma - mb
    return d, (d - t * se, d + t * se)


MET = [("pub15_skill", "pub15 skill", 3), ("s1_acc", "S1-60 acc.", 3), ("s1_unseen_acc", "S1-60 unseen", 3),
       ("btzsc_f1", "BTZSC-500 F1", 3), ("btzsc_unseen_f1", "unseen-4 F1", 3), ("s1_brier", "S1-60 Brier", 3),
       ("pub15_ece", "pub15 ECE", 3), ("flip_perm", "Perm. flips", 3)]
NM_ = {"pub15_skill": "Skill", "s1_acc": "SOne", "s1_unseen_acc": "SOneU", "btzsc_f1": "BT", "btzsc_unseen_f1": "BTU",
       "s1_brier": "SOneBrier", "pub15_ece": "Ece", "flip_perm": "Flip"}
SHOW = ["pub15_skill", "s1_acc", "s1_unseen_acc", "btzsc_f1", "btzsc_unseen_f1", "s1_brier", "pub15_ece", "flip_perm"]
lines = ["\\begin{tabular}{@{}l" + "r" * len(MET) + "@{}}", "\\toprule",
         "Arm & " + " & ".join(m[1] for m in MET) + " \\\\", "\\midrule",
         f"\\multicolumn{{{len(MET) + 1}}}{{@{{}}l}}{{\\textit{{32M: mean $\\pm$ s.d. over seeds ($n$ in brackets)}}}} \\\\"]
def arm_row(a, lab):
    cells = [lab + f" [{len(SEEDS[a])}]"]
    for k, _, nd in MET:
        vv = [s[k] for s in SEEDS[a] if s[k] is not None]
        if not vv:   # not measured (GPU-4 runs: no E4)
            cells.append("--")
            continue
        if len(vv) == 1:   # one seed: value only
            cells.append(f"{vv[0]:.{nd}f}")
            continue
        mu, sd = mean_sd(vv)
        cells.append(f"{mu:.{nd}f}$\\pm${sd:.{nd}f}" if k != "flip_perm" else f"{mu:.3f}$\\pm${sd:.3f}")
    return " & ".join(cells) + " \\\\"


for a, lab in TAB_ARMS:
    lines.append(arm_row(a, lab))
# Released Crivo-32M (full recipe, joint) on the same evaluation subsets: its GPU-1 S1/BTZSC outputs and its released
# public-suite run restricted to the subset ids, official scorers (exp/a1a2/released_on_subsets.py). pub15 is on the
# 12,833 of 13,358 requests present in the released run ("pub15c"; P on the same requests in the text macros).
RS = json.load(open(G3 / "analysis" / "released_subsets.json")) if (G3 / "analysis" / "released_subsets.json").exists() else None
if RS:
    r32 = RS["models"]["crivo-32m"]
    fl32 = E4["systems"]["crivo-32m"]["flip_perm_mean"]["value"]
    lines.append(" & ".join(["Crivo-32M released (joint, full recipe)$^\\ddagger$", f"{r32['pub15c_skill']:.3f}",
                             f"{r32['s1_acc']:.3f}", f"{r32['s1_unseen_acc']:.3f}", f"{r32['btzsc_f1']:.3f}",
                             f"{r32['btzsc_unseen_f1']:.3f}", f"{r32['s1_brier']:.3f}", "--", f"{fl32:.3f}"]) + " \\\\")
    pc = RS["arms_pub15c_skill"]["P"]
    mac("RelThirtyTwoPubc", f"{r32['pub15c_skill']:.3f}")
    mac("PPubc", f"{sum(pc) / len(pc):.3f}")
    for k, nm in (("s1_acc", "SOne"), ("s1_unseen_acc", "SOneU"), ("btzsc_f1", "BT"), ("btzsc_unseen_f1", "BTU")):
        mac(f"RelThirtyTwo{nm}", f"{r32[k]:.3f}")
        mac(f"RelSixtyEight{nm}", f"{RS['models']['crivo-68m'][k]:.3f}")
        pv = [x[k] for x in SEEDS["P"]]
        mac(f"PMean{nm}", f"{sum(pv) / len(pv):.3f}")
        mac(f"PMin{nm}", f"{min(pv):.3f}"); mac(f"PMax{nm}", f"{max(pv):.3f}")
    mac("RelSixtyEightPubc", f"{RS['models']['crivo-68m']['pub15c_skill']:.3f}")
    mac("PubcN", f"{RS['checks']['pub15_common_requests']:,}")
if HAVE_150:
    lines += ["\\midrule", f"\\multicolumn{{{len(MET) + 1}}}{{@{{}}l}}{{\\textit{{150M (Ettin 150M reranker): mean $\\pm$ s.d. over seeds}}}} \\\\"]
    for a, lab in A150:
        lines.append(arm_row(a, lab))
CMP = ([("P", "Jcomp", "P $-$ J-comp (matched compute)")] if HAVE_JCOMP else []) + \
      [("P", "Jsteps", "P $-$ J-steps (matched steps)")] + \
      ([("Jcomp", "Jsteps", "J-comp $-$ J-steps")] if HAVE_JCOMP else []) + \
      [("Jsteps", "J", "J-steps $-$ J"),
       ("JnoBrier", "J", "no Brier $-$ J"), ("JnoKD", "J", "no KD $-$ J"), ("Jraw", "J", "raw init $-$ J")]
for a, b, lab in CMP:
    cells = [lab]
    for k, _, nd in MET:
        d, c = welch([s[k] for s in SEEDS[a]], [s[k] for s in SEEDS[b]])
        sig = c[0] > 0 or c[1] < 0
        cells.append("\\shortstack{" + ("\\textbf{" if sig else "") + f"{d:+.3f}" + ("}" if sig else "") +
                     f"\\\\{{\\tiny[{c[0]:+.3f}, {c[1]:+.3f}]}}}}")
        if a == "P" and b == "Jsteps":
            nm = {"pub15_skill": "Skill", "s1_acc": "SOne", "s1_unseen_acc": "SOneU", "btzsc_f1": "BT",
                  "btzsc_unseen_f1": "BTU", "s1_brier": "SOneBrier", "pub15_ece": "Ece", "flip_perm": "Flip"}[k]
            mac(f"AOne{nm}", f"{d:+.3f}")
            mac(f"AOne{nm}ci", f"[{c[0]:+.3f}, {c[1]:+.3f}]")
        if b == "J" and a in ("JnoBrier", "JnoKD", "Jraw"):
            nm = {"pub15_skill": "Skill", "s1_acc": "SOne", "s1_unseen_acc": "SOneU", "btzsc_f1": "BT",
                  "btzsc_unseen_f1": "BTU", "s1_brier": "SOneBrier", "pub15_ece": "Ece", "flip_perm": "Flip"}[k]
            mac(f"ATwo{a}{nm}", f"{d:+.3f}")
            mac(f"ATwo{a}{nm}ci", f"[{c[0]:+.3f}, {c[1]:+.3f}]")


# revision 1: contrast rows. Primary family (README 20.1a): P - J-comp, P - J-fresh (32M) and P150 - J-comp150 on pub15
# skill, Holm-adjusted Welch p over the three; the other rows are descriptive (unadjusted intervals).
def welch_p(a, b):
    from scipy import stats as st
    return st.ttest_ind(a, b, equal_var=False).pvalue


def ci_cell(d, c):
    sig = c[0] > 0 or c[1] < 0
    return ("\\shortstack{" + ("\\textbf{" if sig else "") + f"{d:+.3f}" + ("}" if sig else "") +
            f"\\\\{{\\tiny[{c[0]:+.3f}, {c[1]:+.3f}]}}}}")


def crow(a, b, lab):
    cells = [lab]
    for k, _, nd in MET:
        xa = [s_[k] for s_ in SEEDS[a] if s_[k] is not None]; xb = [s_[k] for s_ in SEEDS[b] if s_[k] is not None]
        if len(xa) < 2 or len(xb) < 2:
            cells.append("--")
            continue
        d, c = welch(xa, xb)
        cells.append(ci_cell(d, c))
    return " & ".join(cells) + " \\\\"


PRIM = [("P", "Jcomp", "P $-$ J-comp"), ("P", "Jfresh", "P $-$ J-fresh"), ("P150", "Jcomp150", "P $-$ J-comp (150M)")]
PRIM = [x for x in PRIM if x[0] in SEEDS and x[1] in SEEDS]
_pv = sorted(((welch_p([s_["pub15_skill"] for s_ in SEEDS[a]], [s_["pub15_skill"] for s_ in SEEDS[b]]), a, b)
              for a, b, _ in PRIM))
HOLM, _prev = {}, 0.0
for i_, (pv_, a_, b_) in enumerate(_pv):
    _prev = max(_prev, min(1.0, pv_ * (len(_pv) - i_))); HOLM[(a_, b_)] = _prev
lines += ["\\midrule", f"\\multicolumn{{{len(MET) + 1}}}{{@{{}}l}}{{\\textit{{Primary contrasts, Welch 95\\% CI over seeds; pub15 $p$ Holm-adjusted over the three}}}} \\\\"]
for a, b, lab in PRIM:
    hp = HOLM[(a, b)]
    lines.append(crow(a, b, lab + (f" ($p_H$\\,{'$<$' if hp < 0.001 else '='}\\,{max(hp, 0.001):.3f})" if hp >= 0.001 else " ($p_H<$\\,0.001)")))
SEC = [("P", "Jsteps", "P $-$ J-steps"), ("Jfresh", "Jcomp", "J-fresh $-$ J-comp"), ("P150", "Jfresh150", "P $-$ J-fresh (150M)"),
       ("P150", "J150", "P $-$ J (150M)")]
lines += ["\\midrule", f"\\multicolumn{{{len(MET) + 1}}}{{@{{}}l}}{{\\textit{{Secondary contrasts (descriptive)}}}} \\\\"]
for a, b, lab in SEC:
    if a in SEEDS and b in SEEDS:
        lines.append(crow(a, b, lab))
# macros for the text: AFresh* (P - J-fresh), FreshMinusComp*, AOneFifty* (P150 - J-comp150), AOneFiftyFresh*, Holm p
_d, _c = welch([x["pub15_skill"] for x in SEEDS["P"]], [x["pub15_skill"] for x in SEEDS["J"]])   # P - J, fixed before the grid
mac("PMinusJSkill", f"{_d:+.3f}")
mac("PMinusJSkillci", f"[{_c[0]:+.3f}, {_c[1]:+.3f}]")
for (a, b), pre in ((("P", "Jfresh"), "AFresh"), (("Jfresh", "Jcomp"), "FreshMinusComp"), (("P150", "Jcomp150"), "AOneFifty"),
                    (("P150", "Jfresh150"), "AOneFiftyFresh"), (("P150", "J150"), "AOneFiftyJ"), (("Jcomp150", "J150"), "CompMinusJOneFifty")):
    if a not in SEEDS or b not in SEEDS:
        continue
    for k, _, _ in MET:
        xa = [s_[k] for s_ in SEEDS[a] if s_[k] is not None]; xb = [s_[k] for s_ in SEEDS[b] if s_[k] is not None]
        if len(xa) < 2 or len(xb) < 2:
            continue
        d, c = welch(xa, xb)
        mac(f"{pre}{NM_[k]}", f"{d:+.3f}"); mac(f"{pre}{NM_[k]}ci", f"[{c[0]:+.3f}, {c[1]:+.3f}]")
        mac(f"{pre}{NM_[k]}Hi", f"{c[1]:+.3f}")
if HAVE_JFRESH:   # the verdict recorded before the runs used J-fresh seeds 0-2
    for k in ("pub15_skill", "s1_acc", "btzsc_f1", "s1_unseen_acc", "btzsc_unseen_f1"):
        d_, c_ = welch([x[k] for x in SEEDS["P"]], [x[k] for x in SEEDS_JF3])
        mac(f"AFreshThree{NM_[k]}", f"{d_:+.3f}"); mac(f"AFreshThree{NM_[k]}ci", f"[{c_[0]:+.3f}, {c_[1]:+.3f}]")
    mac("NFresh", str(len(SEEDS["Jfresh"])))
    _pv3 = welch_p([x["pub15_skill"] for x in SEEDS["P"]], [x["pub15_skill"] for x in SEEDS_JF3])
for a_ in ("Jfresh", "J150", "Jcomp150", "Jfresh150", "P150"):
    if a_ in SEEDS:
        for k, _, _ in MET:
            vv = [s_[k] for s_ in SEEDS[a_] if s_[k] is not None]
            if vv:
                mac(f"{a_.replace('150', 'OneFifty')}Mean{NM_[k]}", f"{sum(vv) / len(vv):.3f}")
for (a, b), nm in ((("P", "Jcomp"), "HolmPJcomp"), (("P", "Jfresh"), "HolmPJfresh"), (("P150", "Jcomp150"), "HolmPOneFifty")):
    if (a, b) in HOLM:
        mac(nm, "$<$0.001" if HOLM[(a, b)] < 0.001 else f"{HOLM[(a, b)]:.2f}")
mac("NSeedsFive", str(len(SEEDS["P"])))
# revision 1: per-benchmark P - J-fresh on pub15 (a1a2/analyze_a1.py --ref Jfresh -> results_gpu5/analysis)
_af = EXP / "results_gpu5/analysis/a1_analysis.json"
if _af.exists():
    import statistics as _stt
    _r = [b["d_skill"]["P-Jfresh"] for b in json.load(open(_af))["pub15"]["per_benchmark"]]
    mac("FbUp", str(sum(x["diff"] > 1e-9 for x in _r))); mac("FbDown", str(sum(x["diff"] < -1e-9 for x in _r)))
    mac("FbSigUp", str(sum(x["boot_ci95"][0] > 0 for x in _r))); mac("FbSigDown", str(sum(x["boot_ci95"][1] < 0 for x in _r)))
    mac("FbMedian", f"{_stt.median(x['diff'] for x in _r):+.3f}")
# revision 1 (R4.10): batched throughput of the two 32M readers on the 1,000 latency requests (GPU-5 tp/), both passes
_tp = {}
for nm_ in ("joint", "peropt"):
    f_ = G5 / "tp" / f"{nm_}.json"
    if f_.exists():
        rr = json.load(open(f_))["runs"]
        _tp[nm_] = {b: sum(r["req_per_s"] for r in rr if r["batch"] == b) / sum(1 for r in rr if r["batch"] == b) for b in (1, 128)}
if len(_tp) == 2:
    mac("TpJointOne", f"{_tp['joint'][1]:.0f}"); mac("TpJointBig", f"{_tp['joint'][128]:.0f}")
    mac("TpPerOne", f"{_tp['peropt'][1]:.0f}"); mac("TpPerBig", f"{_tp['peropt'][128]:.0f}")
    mac("TpRatioBig", f"{_tp['joint'][128] / _tp['peropt'][128]:.1f}"); mac("TpRatioOne", f"{_tp['joint'][1] / _tp['peropt'][1]:.1f}")
for nm_, key_ in (("BekkoFourHundred", "bekko-400m"), ("DinahOne", "dinah-1")):
    f_ = G5 / "e6" / f"{key_}.gpu.json"
    if f_.exists():
        mac(f"GpuMed{nm_}", f"{json.load(open(f_))['median_ms']:.1f}")
# cross-box sensitivity (README 20.1a): P - J-comp on the GPU-5 seeds only (s3, s4 of both arms)
if len(SEEDS["P"]) == 5 and len(SEEDS["Jcomp"]) == 5:
    d_, c_ = welch([x["pub15_skill"] for x in SEEDS["P"][3:]], [x["pub15_skill"] for x in SEEDS["Jcomp"][3:]])
    mac("SensPJcompSkill", f"{d_:+.3f}"); mac("SensPJcompSkillci", f"[{c_[0]:+.3f}, {c_[1]:+.3f}]")
    if "Jfresh" in SEEDS:   # J-fresh ran entirely in GPU-5: compare with the GPU-5 seeds of P and J-comp only
        d_, c_ = welch([x["pub15_skill"] for x in SEEDS["P"][3:]], [x["pub15_skill"] for x in SEEDS["Jfresh"]])
        mac("SensPJfreshSkill", f"{d_:+.3f}"); mac("SensPJfreshSkillci", f"[{c_[0]:+.3f}, {c_[1]:+.3f}]")
        d_, c_ = welch([x["pub15_skill"] for x in SEEDS["Jfresh"]], [x["pub15_skill"] for x in SEEDS["Jcomp"][3:]])
        mac("SensFreshCompSkill", f"{d_:+.3f}"); mac("SensFreshCompSkillci", f"[{c_[0]:+.3f}, {c_[1]:+.3f}]")
# revision 1 (R4.5): Gemma-3-1B-it chat readout with four cyclic orders on S1-60, and its GPU latency (two orders)
_gk4 = G5 / "inf" / "s1_60" / "chat-gemma-3-1b-k4.score.json"
if _gk4.exists():
    mac("GemmaKFourSOneSixty", f"{json.load(open(_gk4))['summary']['accuracy']:.3f}")
_gl = G5 / "e6" / "chat-gemma-3-1b-k2.gpu.json"
if _gl.exists():
    _g = json.load(open(_gl)); mac("GemmaChatMed", f"{_g['median_ms']:.1f}"); mac("GemmaChatUnsup", str(_g["unsupported"]))
# revision 1 (R1.5, R5.1): unanswered BTZSC questions per comparator (tables5.json)
_t5 = EXP / "stats/gpu5/tables5.json"
if _t5.exists():
    _T5 = json.load(open(_t5))["btzsc"]
    for k_, nm_ in (("gliclass-instruct-large", "GliLarge"), ("gliclass-instruct-base", "GliBase"), ("mbi-large", "Mbi"), ("dinah-1", "Dinah")):
        if k_ in _T5:
            mac(f"BTUnans{nm_}", f"{_T5[k_]['unanswered_questions']:,}")


def welch4(a, b, c, d):
    """(mean a - mean b) - (mean c - mean d), Welch-Satterthwaite df over the four cells' variances (README 18.y.1 C4)."""
    from scipy import stats as st
    parts = [mean_sd(x) + (len(x),) for x in (a, b, c, d)]
    diff = (parts[0][0] - parts[1][0]) - (parts[2][0] - parts[3][0])
    v = [sd ** 2 / n for _, sd, n in parts]
    se2 = sum(v)
    df = se2 ** 2 / sum(vi ** 2 / (n - 1) for vi, (_, _, n) in zip(v, parts))
    t = st.t.ppf(0.975, df)
    return diff, (diff - t * math.sqrt(se2), diff + t * math.sqrt(se2))


def ci_cell(d, c):
    sig = c[0] > 0 or c[1] < 0
    return ("\\shortstack{" + ("\\textbf{" if sig else "") + f"{d:+.3f}" + ("}" if sig else "") +
            f"\\\\{{\\tiny[{c[0]:+.3f}, {c[1]:+.3f}]}}}}")


TT = {}   # 2x2 contrasts (README 18.y.1): C1 Praw-JrawComp, C2 P-Praw, C3 Jcomp-JrawComp, C4 interaction
if HAVE_2X2:
    lines += ["\\midrule", f"\\multicolumn{{{len(MET) + 1}}}{{@{{}}l}}{{\\textit{{Initialisation $2\\times2$, Welch 95\\% CI over seeds}}" + "} \\\\"]
    for cn, lab, spec in (("Cone", "C1: P-raw $-$ J-comp-raw", ("Praw", "JrawComp")),
                          ("Ctwo", "C2: P $-$ P-raw", ("P", "Praw")),
                          ("Cthree", "C3: J-comp $-$ J-comp-raw", ("Jcomp", "JrawComp")),
                          ("Cfour", "C4: C2 $-$ C3 (interaction)", ("P", "Praw", "Jcomp", "JrawComp"))):
        cells = [lab]
        for k, _, nd in MET:
            if k == "flip_perm":
                cells.append("--")
                continue
            xs = [[s[k] for s in SEEDS[x]] for x in spec]
            d, c = welch(*xs) if len(spec) == 2 else welch4(*xs)
            TT[f"{cn}{NM_[k]}"] = f"{d:+.3f}"
            TT[f"{cn}{NM_[k]}ci"] = f"[{c[0]:+.3f}, {c[1]:+.3f}]"
            cells.append(ci_cell(d, c))
        lines.append(" & ".join(cells) + " \\\\")
    for k, _, _ in MET:   # secondary: compute effect at raw init (JrawComp - Jraw), descriptive
        if k == "flip_perm":
            continue
        d, c = welch([s[k] for s in SEEDS["JrawComp"]], [s[k] for s in SEEDS["Jraw"]])
        TT[f"JrawCompMinusJraw{NM_[k]}"] = f"{d:+.3f}"
        TT[f"JrawCompMinusJraw{NM_[k]}ci"] = f"[{c[0]:+.3f}, {c[1]:+.3f}]"
    for a_ in ("Praw", "JrawComp"):
        for k, _, _ in MET:
            if k == "flip_perm":
                continue
            mu, sd = mean_sd([s[k] for s in SEEDS[a_]])
            TT[f"{a_}Mean{NM_[k]}"] = f"{mu:.3f}"
    _c4 = _load(G4 / "compare.json") or {}
    _tr4 = _c4.get("training_runs", {})
    TT["OomGpuFour"] = f"{sum(v.get('oom_skips', 0) for v in _tr4.values())}"
    TT["TwoTwoN"] = str(min(len(SEEDS[x]) for x in ("P", "Praw", "Jcomp", "JrawComp")))
for k, v in TT.items():
    mac(k, v)
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_ablation.tex", "\n".join(lines) + "\n")
# revision 1: objective and initialisation of the joint reader (A2), Appendix D: arm means and differences to J
_a2 = ["\\begin{tabular}{@{}l" + "r" * len(MET) + "@{}}", "\\toprule", "Arm & " + " & ".join(m[1] for m in MET) + " \\\\", "\\midrule"]
for a_, lab_ in [("J", "J (released reader)")] + ARMS[3:5] + [("Jraw", "J-raw (J from raw encoder)")]:
    _a2.append(arm_row(a_, lab_))
_a2 += ["\\midrule", f"\\multicolumn{{{len(MET) + 1}}}{{@{{}}l}}{{\\textit{{Differences to J, Welch 95\\% CI over seeds}}}} \\\\"]
for a_, lab_ in (("JnoBrier", "no Brier $-$ J"), ("JnoKD", "no KD $-$ J"), ("Jraw", "raw init $-$ J")):
    _a2.append(crow(a_, "J", lab_))
_a2 += ["\\bottomrule", "\\end{tabular}"]
write("tab_a2.tex", "\n".join(_a2) + "\n")
for a, _ in ARMS:
    mu, _ = mean_sd([s["pub15_skill"] for s in SEEDS[a]])
    mac(f"ASkill{a}", f"{mu:.3f}")

# ===================================================================== GPU-3 (pending): Jcomp, Praw, latency
# Jcomp = joint reader trained to (about) P's compute on the same 150k rows, 3 seeds; Praw = P from the raw Ettin-32M
# encoder, 1 seed. Expected layout: G3/ev/Jcomp_s{0,1,2}/ and G3/ev/Praw_s0/ with the GPU-2 file names
# (pub15/s1_60/btzsc500 score files, e4/flips.json). Until they exist every value macro is \pendingval and the
# \ifhave... switches are false, so the sentences wrapped in \whenJcomp{...} etc. print nothing in final mode.
PEND = {}
PSW = {}
PSW["Jcomp"] = HAVE_JCOMP
NM = {"pub15_skill": "Skill", "s1_acc": "SOne", "s1_unseen_acc": "SOneU", "btzsc_f1": "BT", "btzsc_unseen_f1": "BTU",
      "s1_brier": "SOneBrier", "pub15_ece": "Ece", "flip_perm": "Flip"}
if HAVE_JCOMP:
    for k, _, nd in MET:
        mu, _ = mean_sd([x[k] for x in SEEDS["Jcomp"]])
        PEND[f"Jcomp{NM[k]}"] = f"{mu:.3f}"
        d, c = welch([x[k] for x in SEEDS["P"]], [x[k] for x in SEEDS["Jcomp"]])
        PEND[f"AOneComp{NM[k]}"] = f"{d:+.3f}"
        PEND[f"AOneComp{NM[k]}ci"] = f"[{c[0]:+.3f}, {c[1]:+.3f}]"
        PEND[f"AOneComp{NM[k]}sig"] = "1" if (c[0] > 0 or c[1] < 0) else "0"
        d, c = welch([x[k] for x in SEEDS["Jcomp"]], [x[k] for x in SEEDS["J"]])
        PEND[f"JcompMinusJ{NM[k]}"] = f"{d:+.3f}"
        PEND[f"JcompMinusJ{NM[k]}ci"] = f"[{c[0]:+.3f}, {c[1]:+.3f}]"
else:
    for k, _, _ in MET:
        for f in (f"Jcomp{NM[k]}", f"AOneComp{NM[k]}", f"AOneComp{NM[k]}ci", f"JcompMinusJ{NM[k]}", f"JcompMinusJ{NM[k]}ci"):
            PEND[f] = None
PSW["Praw"] = HAVE_PRAW
if HAVE_PRAW:
    for k, _, _ in MET:
        vv = [x[k] for x in SEEDS["Praw"] if x[k] is not None]
        pmk = sum(vv) / len(vv)
        PEND[f"Praw{NM[k]}"] = f"{pmk:.3f}"
        PEND[f"PrawMinusP{NM[k]}"] = f"{pmk - mean_sd([x[k] for x in SEEDS['P']])[0]:+.3f}"
else:
    for k, _, _ in MET:
        PEND[f"Praw{NM[k]}"] = PEND[f"PrawMinusP{NM[k]}"] = None
# re-measured latency
PSW["GpuLat"] = HAVE_GPU_LAT
PSW["CpuLat"] = HAVE_CPU_LAT
gj, gp, gq = g3_pick(E6G3, ["crivo-32m-v2"]), g3_pick(E6G3, GPU_PO), g3_pick(E6G3, GPU_PO_Q)
for nm_, d_ in (("GpuThreeJoint", gj), ("GpuThreePeropt", gp), ("GpuThreePeroptQ", gq)):
    for k, suf in (("median_ms", "Median"), ("mean_ms", "Mean"), ("p95_ms", "PNineFive")):
        PEND[nm_ + suf] = f"{d_[k]:.1f}" if (HAVE_GPU_LAT and d_ and d_.get(k) is not None) else None
PEND["GpuThreeN"] = f"{gj['n']:,}" if HAVE_GPU_LAT else None
PEND["GpuThreeMedianRatio"] = f"{gp['median_ms'] / gj['median_ms']:.2f}" if HAVE_GPU_LAT else None
PEND["GpuThreeMeanRatio"] = f"{gp['mean_ms'] / gj['mean_ms']:.1f}" if HAVE_GPU_LAT else None
PEND["GpuThreePNineFiveRatio"] = f"{gp['p95_ms'] / gj['p95_ms']:.0f}" if HAVE_GPU_LAT else None
PEND["GpuThreeMeanRatioQ"] = f"{gq['mean_ms'] / gj['mean_ms']:.1f}" if (HAVE_GPU_LAT and gq) else None
PEND["GpuThreePNineFiveRatioQ"] = f"{gq['p95_ms'] / gj['p95_ms']:.0f}" if (HAVE_GPU_LAT and gq) else None
cs, cd = g3_pick(E6C3, ["crivo-17m"]), g3_pick(E6C3, ["nli-deberta-v3-large-zs2", "nli-deberta"])
PEND["CpuSameSeventeenMedian"] = f"{cs['median_ms']:.1f}" if HAVE_CPU_LAT else None
PEND["CpuSameDebertaMedian"] = f"{cd['median_ms']:.0f}" if HAVE_CPU_LAT else None
PEND["CpuSameSeventeenMean"] = f"{cs['mean_ms']:.0f}" if HAVE_CPU_LAT else None
PEND["CpuSameDebertaMean"] = f"{cd['mean_ms']:,.0f}" if HAVE_CPU_LAT else None
PEND["CpuSameRatio"] = f"{cd['median_ms'] / cs['median_ms']:.0f}" if HAVE_CPU_LAT else None
PEND["CpuSameN"] = f"{cs['n']}" if HAVE_CPU_LAT else None
# training tokens logged by train_ablate.py (GPU-3 only; GPU-2's P did not log them), from compare.json
_cmp = _load(G3 / "compare.json") or {}
_tr = _cmp.get("training_runs", {})
_tj = [_tr[f"Jcomp_s{k}"]["tokens_total"] for k in range(3) if f"Jcomp_s{k}" in _tr]
_tp = _tr.get("Praw_s0", {}).get("tokens_total")
PEND["TokJcomp"] = f"{sum(_tj) / len(_tj) / 1e6:.1f}" if _tj else None
PEND["TokPraw"] = f"{_tp / 1e6:.1f}" if _tp else None
PEND["TokRatio"] = f"{_tp / (sum(_tj) / len(_tj)):.2f}" if (_tj and _tp) else None
PEND["OomJcompPraw"] = f"{sum(v.get('oom_skips', 0) for v in _tr.values())}" if _tr else None
# Jcomp - Jsteps and Praw - Jraw (descriptive)
if HAVE_JCOMP:
    for k, _, _ in MET:
        d, c = welch([x[k] for x in SEEDS["Jcomp"]], [x[k] for x in SEEDS["Jsteps"]])
        PEND[f"JcompMinusJsteps{NM[k]}"] = f"{d:+.3f}"
        PEND[f"JcompMinusJsteps{NM[k]}ci"] = f"[{c[0]:+.3f}, {c[1]:+.3f}]"
if HAVE_PRAW:   # reranker-initialisation gain at J's budget (descriptive; the 3-seed 2x2 contrasts are the \C* macros)
    PEND["InitGainJ"] = f"{mean_sd([x['pub15_skill'] for x in SEEDS['J']])[0] - mean_sd([x['pub15_skill'] for x in SEEDS['Jraw']])[0]:.3f}"
ptxt = ["% generated by tables/make_tables.py"]
for sw, on in PSW.items():
    pass   # revision 1: every result is in; no switches or placeholders are emitted
    # \when<sw>{text}: the text when the result exists; otherwise a \pending marker (nothing in final mode)
    assert on, f"missing result: {sw}"
for k, v in PEND.items():
    assert v is not None, f"missing value: {k}"
    ptxt.append(f"\\newcommand{{\\{k}}}{{{v}}}")
write("pending.tex", "\n".join(ptxt) + "\n")
print("GPU-3 switches:", PSW)

# ===================================================================== v1 vs v2 (selection) and per-benchmark (appendix)
PANELS = {  # internal panels (model cards; facts.md section 4) -- not board numbers
    "150M v1": (0.459, 0.150), "150M v2": (0.556, 0.224), "32M v1": (0.390, 0.019), "32M v2": (0.453, 0.126)}
cols = [("150M v1", model("crivo-150m", D032), "0.3.2"), ("150M v2", model("crivo-150m-v2"), "0.4"),
        ("32M v1", model("crivo-32m", D032), "0.3.2"), ("32M v2", model("crivo-32m-v2"), "0.4")]
lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", " & " + " & ".join(c[0] for c in cols) + " \\\\", "\\midrule",
         "SS-core panel (internal) & " + " & ".join(f"{PANELS[c[0]][0]:.3f}" for c in cols) + " \\\\",
         "ND-proxy panel (internal) & " + " & ".join(f"{PANELS[c[0]][1]:.3f}" for c in cols) + " \\\\",
         "Public index (self-run) & " + " & ".join(f"{c[1]['v03']['pub']:.2f}" for c in cols) + " \\\\",
         "\\textbf{Private same skills (board)} & " + " & ".join(f"\\textbf{{{c[1]['v03']['same_skills']:.2f}}}" for c in cols) + " \\\\",
         "Private new domains (board) & " + " & ".join(f"{c[1]['v03']['new_domains']:.2f}$^{{{c[2]}}}$" for c in cols) + " \\\\",
         "\\bottomrule", "\\end{tabular}"]
write("tab_v1v2.tex", "\n".join(lines) + "\n")
mac("SSOneFiftyVOne", f"{model('crivo-150m', D032)['v03']['same_skills']:.2f}")
mac("PubOneFiftyVOne", f"{model('crivo-150m', D032)['v03']['pub']:.2f}")
mac("FullOneFiftyVOne", f"{model('crivo-150m', D032)['v03']['v']:.2f}")
mac("FullThirtyTwoVOne", f"{model('crivo-32m', D032)['v03']['v']:.2f}")


def deltas(e1, e2):
    m1, m2 = model(e1, D032), model(e2)
    out = []
    for a in AREAS:
        for b in a["panel"]:
            p1, p2 = private_skill(m1, b["id"]), private_skill(m2, b["id"])
            q1, q2 = public_skill(m1, b["id"]), public_skill(m2, b["id"])
            if None in (p1, p2, q1, q2):
                continue
            out.append((b["short"], p1, p2, q1, q2))
    return out


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


d150 = deltas("crivo-150m", "crivo-150m-v2")
mac("RDeltaOneFifty", f"{corr([r[4] - r[3] for r in d150], [r[2] - r[1] for r in d150]):.2f}")
mac("NDeltaOneFifty", len(d150))
d150.sort(key=lambda r: r[2] - r[1])
pick = d150[:7] + d150[-6:][::-1]
lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
         "Benchmark & Private v1 & Private v2 & $\\Delta$ private & $\\Delta$ public \\\\", "\\midrule"]
for i, (n, p1, p2, q1, q2) in enumerate(pick):
    if i == 7:
        lines.append("\\midrule")
    lines.append(f"{esc(n)} & {p1:.2f} & {p2:.2f} & {p2 - p1:+.2f} & {q2 - q1:+.2f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_v1v2_bench.tex", "\n".join(lines) + "\n")

# Prumo per-benchmark transfer correlation (board data)
P = model("prumo")
pp = [(public_skill(P, b["id"]), private_skill(P, b["id"])) for a in AREAS for b in a["panel"]]
pp = [t for t in pp if None not in t]
mac("RPrumoTransfer", f"{corr([t[0] for t in pp], [t[1] for t in pp]):.2f}")
mac("NPrumoTransfer", len(pp))

# ===================================================================== macros file

# ===================================================================== revision 1 (R1.9b): related training sources of unseen sets
S1S = json.load(open(EXP / "stats/gpu1_r1_strict/s1.json"))
_S1CS = json.load(open(EXP / "audit_r1/s1arena_contamination_strict.json"))
from collections import defaultdict  # noqa: E402
_dom = defaultdict(lambda: [0, 0])
for t, v in _S1CS.items():
    c = v["class"] if isinstance(v, dict) else v
    if c in ("unseen", "seen-related-type"):
        _dom[t.split("/")[0]][0] += 1
        _dom[t.split("/")[0]][1] += c == "seen-related-type"
lines = ["\\begin{tabular}{@{}llr@{}}", "\\toprule", "Unseen set & Related training sources & Rows \\\\", "\\midrule"]
for ds in ("appreviews", "empathetic", "trueteacher", "capsotu"):
    rel = BTC[ds]["v2"].get("related") or {}
    src = ", ".join(f"\\texttt{{{esc(k)}}}" for k in rel) if rel else "none"
    lines.append(f"BTZSC {ds} & {src} & {thou(sum(rel.values())) if rel else '0'} \\\\")
lines.append("\\midrule")
lines.append("\\multicolumn{3}{@{}l}{S1-Arena: unseen tasks with a seen task of the same type (domain/type)} \\\\")
for d in sorted(_dom):
    n, r = _dom[d]
    lines.append(f"\\quad {esc(d)} & {r} of {n} tasks & -- \\\\")
_tot = sum(v[0] for v in _dom.values()); _rel = sum(v[1] for v in _dom.values())
lines.append(f"\\quad all & {_rel} of {_tot} tasks & -- \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("tab_related.tex", "\n".join(lines) + "\n")
mac("SOneNStrict", _tot - _rel)
_S17 = json.load(open(EXP / "stats/gpu1_r1_17m/s1.json"))["item_mode"]   # R1.9d: 17M unseen counting its teacher's data
mac("SOneNUnseenSeventeen", _S17["n_groups"]["unseen"])
_p17 = [x for x in _S17["unseen"]["macro"]["pairs"] if x["a"] == "crivo-17m" and x["b"] == "nli-deberta-v3-large-zs2"][0]
mac("SOneTeacherDSeventeen", fmt(_p17["diff"], 3, sign=True))
mac("SOneTeacherDSeventeenci", f"[{fmt(_p17['ci95'][0], 3, sign=True)}, {fmt(_p17['ci95'][1], 3, sign=True)}]")
for lab, key in (("Seventeen", "crivo-17m"), ("OneB", "crivo-1b")):
    mac(f"SOneSeen{lab}", f"{S1['item_mode']['seen']['macro']['own'][key]['value']:.3f}")
    mac(f"SOneUnseen{lab}", f"{S1['item_mode']['unseen']['macro']['own'][key]['value']:.3f}")
mac("SOneNRelated", _rel)
for lab, key in (("SixtyEight", "crivo-68m"), ("OneFifty", "crivo-150m"), ("Seventeen", "crivo-17m")):
    _p = [x for x in S1S["item_mode"]["unseen"]["macro"]["pairs"] if x["a"] == key and x["b"] == "nli-deberta-v3-large-zs2"][0]
    mac(f"SOneStrictD{lab}", f"{_p['diff']:+.3f}")
    mac(f"SOneStrictD{lab}ci", f"[{_p['ci95'][0]:+.3f}, {_p['ci95'][1]:+.3f}]")

# revision 1 (R5.4): seen sets with the overlapping items removed (stats/decontam.py)
DEC = json.load(open(EXP / "stats/gpu1_r1/decontam.json"))
mac("DecHitsSOne", f"{DEC['s1']['hit_items_in_seen']:,}")
mac("DecHitsBT", f"{DEC['btzsc']['hit_items_in_seen']:,}")
_dmax = max(abs(v["seen_full"] - v["seen_decontam"]) for b in ("s1", "btzsc") for v in DEC[b].values() if isinstance(v, dict))
mac("DecMaxChange", f"{_dmax:.3f}")

# revision 1 (R1.8): Crivo-150M v1 on BTZSC, on the datasets unseen for its own training data
_v1u = [d for d, v in BTC.items() if v["150Mv1"]["class"].startswith("unseen")]
_v1 = json.load(open(EXP / "results_gpu/btzsc/crivo-150m-v1.score.json"))["by_dataset"]
_PUB = json.load(open(EXP / "btzsc/published.json"))
def _pf(v):
    return sum(v["by_dataset"][d] for d in _v1u) / len(_v1u)
def _pp(v):
    x = str(v.get("params", ""))
    return float(x[:-1]) * (1e9 if x.endswith("B") else 1e6) if x[-1:] in "BM" and x[:-1].replace(".", "").isdigit() else None
_sub1b = sorted(((_pf(v), m, v["params"]) for m, v in _PUB.items() if (_pp(v) or 9e9) < 1e9), reverse=True)
mac("BTVoneNUnseen", len(_v1u))
mac("BTVoneUnseen", f"{sum(_v1[d]['macro_f1'] for d in _v1u) / len(_v1u):.3f}")
mac("BTVoneBestSubOneB", f"{_sub1b[0][0]:.3f}")
mac("BTVoneBestSubOneBName", esc(_sub1b[0][1]))
mac("BTVoneBestSubOneBParams", _sub1b[0][2])

# revision 1 (R5 minor 2): published compact encoders above Crivo-68M/150M on unseen-4 (unpaired)
_u4 = [d for d, v in BTC.items() if v["v2"]["class"] == "unseen"]
for lab, m in (("GteRr", "gte-reranker-modernbert-base"), ("EFive", "e5-base-v2")):
    mac(f"BTPub{lab}", f"{sum(_PUB[m]['by_dataset'][d] for d in _u4) / len(_u4):.3f}")
    mac(f"BTPub{lab}Params", _PUB[m]["params"])

# revision 1 (R5.5): v1 against the released 150M on calibration and BTZSC
mac("EceOneFiftyVOne", f"{CAL['overall']['c150v1']['bench']['ece15']:.3f}")
mac("EceOneFiftyVTwo", f"{CAL['overall']['c150v2']['bench']['ece15']:.3f}")
_b22 = BT["score_mode"]["all22"]["macro_f1"]["own"]
mac("BTAllOneFiftyVOne", f"{_b22['crivo-150m-v1']['value']:.3f}")
mac("BTAllOneFiftyVTwo", f"{_b22['crivo-150m']['value']:.3f}")

# revision 1 (R4.7): temperature scaling on unseen S1-Arena tasks (e5/temp_scale_s1.py)
TSC = json.load(open(EXP / "e5/out/temp_scale_s1.json"))
_cr = ["crivo-17m", "crivo-32m", "crivo-68m", "crivo-150m", "crivo-400m", "crivo-1b"]
_m = TSC["models"]
mac("TsCalibReq", f"{TSC['calibration_requests']:,}")
mac("TsTMin", f"{min(_m[k]['T'] for k in _cr):.2f}"); mac("TsTMax", f"{max(_m[k]['T'] for k in _cr):.2f}")
mac("TsBrierBeforeMin", f"{min(_m[k]['test_brier_before'] for k in _cr):.3f}")
mac("TsBrierBeforeMax", f"{max(_m[k]['test_brier_before'] for k in _cr):.3f}")
mac("TsBrierAfterMin", f"{min(_m[k]['test_brier_after'] for k in _cr):.3f}")
mac("TsBrierAfterMax", f"{max(_m[k]['test_brier_after'] for k in _cr):.3f}")
mac("TsBrierUniform", f"{TSC['uniform']['brier']:.3f}")
mac("TsEceBeforeMin", f"{min(_m[k]['test_ece_before'] for k in _cr):.3f}")
mac("TsEceBeforeMax", f"{max(_m[k]['test_ece_before'] for k in _cr):.3f}")
mac("TsEceAfterMin", f"{min(_m[k]['test_ece_after'] for k in _cr):.3f}")
mac("TsEceAfterMax", f"{max(_m[k]['test_ece_after'] for k in _cr):.3f}")
mac("TsPTBrierMin", f"{min(_m[k]['per_task_brier_after'] for k in _cr):.3f}")
mac("TsPTBrierMax", f"{max(_m[k]['per_task_brier_after'] for k in _cr):.3f}")
mac("TsPTEceMin", f"{min(_m[k]['per_task_ece_after'] for k in _cr):.3f}")
mac("TsPTEceMax", f"{max(_m[k]['per_task_ece_after'] for k in _cr):.3f}")
mac("TsPTCalibN", f"{_m['crivo-17m']['calib_requests_per_task_median']:.0f}")

# revision 1 (R4.10, R2.7): GPU latency by number of options and state length (e6/latency_strata.py)
LST = json.load(open(EXP / "e6/latency_strata.json"))
def _r(b, grp="by_options"):
    v = LST[grp][b]
    return v["per-option"]["mean"] / v["joint"]["mean"]
mac("LatNSmall", LST["by_options"]["1-16"]["joint"]["n"] if "1-16" in LST["by_options"] else
    LST["by_options"]["1-4"]["joint"]["n"] + LST["by_options"]["5-16"]["joint"]["n"])
mac("LatRatioSmall", f"{max(_r('1-4'), _r('5-16')):.1f}")
mac("LatRatioMid", f"{_r('17-64'):.0f}")
mac("LatRatioMany", f"{_r('65-inf'):.0f}")
mac("LatRatioLongState", f"{_r('8001-inf', 'by_state_chars'):.0f}")
mac("LatPNineFivePerOptMid", f"{LST['by_options']['17-64']['per-option']['p95']:.0f}")
mac("LatPNineFiveJointMid", f"{LST['by_options']['17-64']['joint']['p95']:.0f}")

# revision 1 (R2.4): training mix of the v2 family by block and stage (exp/audit_raw/src_counts.json)
_SRC = json.load(open(EXP / "audit_raw/src_counts.json"))
_BLK = [("bekko", "Bekko System One data (subsets capped at 1,200 rows)"),
        ("t3", "tasksource families"),
        ("t2", "rows of other blocks rewritten into other request layouts (opaque labels, none-of-the-above added or removed)"),
        ("src400", "sibling sources of the suite's skills, rewritten"),
        ("gen400", "code-generated decision families with exact labels"),
        ("proc", "procedural typed decisions"),
        ("pub", "train splits of the public suite's source datasets (capped at 5,000 rows per source)"),
        ("extra", "further train sources of suite skills (CLadder, function calling, SentFin) and smart-home cases built from the suite's templates"),
        ("apibank_syn", "synthetic tool-use dialogues built from public function-calling data"),
        ("t1", "Project Gutenberg text items")]
_cnt = {}
for st in (1, 2, 3):
    c = defaultdict(int)
    for k, n in _SRC[f"mix400_s{st}.train.jsonl.gz"].items():
        c[k.split("/")[0]] += n
    _cnt[st] = c
lines = ["\\begin{tabular}{@{}p{0.52\\columnwidth}rrr@{}}", "\\toprule", "Block & Stage 1 & Stage 2 & Stage 3 \\\\", "\\midrule"]
for key, desc in _BLK:
    lines.append(f"{desc} & " + " & ".join(thou(_cnt[st][key]) if _cnt[st][key] else "--" for st in (1, 2, 3)) + " \\\\")
_known = {k for k, _ in _BLK}
assert all(set(_cnt[st]) <= _known for st in (1, 2, 3)), {st: set(_cnt[st]) - _known for st in (1, 2, 3)}
lines += ["\\midrule", "Total & " + " & ".join(thou(sum(_cnt[st].values())) for st in (1, 2, 3)) + " \\\\",
          "\\bottomrule", "\\end{tabular}"]
write("tab_mix.tex", "\n".join(lines) + "\n")

# revision 1 (R4.10, R5.6): paired CPU latency on 1,000 requests with bootstrap intervals (e6/cpu_r1_stats.py)
CR1 = json.load(open(EXP / "results_cpu/e6cpu_r1/stats.json"))
mac("CpuROneN", f"{CR1['requests']:,}")
mac("CpuROneCpu", CR1["cpu"].replace(" 64-Core Processor", ""))
for k, lab in (("ratio_median", "Median"), ("ratio_mean", "Mean"), ("ratio_p95", "PNineFive")):
    _f = ".2f" if CR1[k] < 10 else ".1f"   # the median ratio is near 2: two decimals, so its interval is not collapsed
    mac(f"CpuROneRatio{lab}", f"{CR1[k]:{_f}}")
    mac(f"CpuROneRatio{lab}ci", f"[{CR1[k + '_ci'][0]:{_f}}, {CR1[k + '_ci'][1]:{_f}}]")
mac("CpuROneJointMedian", f"{CR1['joint']['median_ms']:.0f}")
mac("CpuROnePerMedian", f"{CR1['per_option']['median_ms']:.0f}")
mac("CpuROneJointMean", f"{CR1['joint']['mean_ms']:.0f}")
mac("CpuROnePerMean", f"{CR1['per_option']['mean_ms']:,.0f}")

txt = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in MACROS.items())
write("stats.tex", txt)
print(len(MACROS), "macros")
