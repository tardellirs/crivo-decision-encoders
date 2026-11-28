"""Comparator and best-case-baseline rows of the S1-Arena and BTZSC tables (README §20, blocks 3-5), with the paper's own
statistics: stats/paired_bootstrap.py, UNCHANGED, run on a merged result folder (GPU-1 systems + GPU-5 systems, by
symlink) with the new systems appended to its LABEL / BASELINES lists at run time, so every new system gets the same
item-level paired bootstrap (B = 2,000, seed 0) and is paired with every Crivo. Plus, per new system: unanswered
questions (final status per id), the tokenizer census (requests read whole / cut / refused; all and unseen tasks),
latency on lat1000 (GPU, one request at a time) and, for the readers, batched throughput.

    python3 -I gpu5/tables5.py --res1 results_gpu --res5 results_gpu5 --out stats/gpu5 [--bench s1 btzsc] [--skip_extract]
Outputs: <out>/{s1,btzsc}.json (paired_bootstrap format), <out>/item/, <out>/tables5.json and tables5.md.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "stats"))
import paired_bootstrap as pb  # noqa: E402

NEW = {"bekko-17m": "Bekko v0 17M", "bekko-68m": "Bekko v0 68M", "bekko-400m": "Bekko v0 400M", "dinah-1": "Dinah-1 (150M + experts)",
       "gliclass-instruct-large": "GLiClass-instruct large", "gliclass-instruct-base": "GLiClass-instruct base",
       "mbi-large": "ModernBERT-Large-Instruct", "unimc-235m": "UniMC ALBERT-235M (en)",
       "nli-deberta-v3-large-zs2-win": "DeBERTa-v3-large zs-v2, windows", "nli-bart-large-mnli-win": "BART-large-MNLI, windows",
       "chat-gemma-3-1b-k2": "Gemma-3-1B-it chat, 2 orders",
       "chat-qwen3-0.6b-k2": "Qwen3-0.6B chat, 2 orders"}   # GPU-5r
EXTRA_PAIRS = [("nli-deberta-v3-large-zs2-win", "nli-deberta-v3-large-zs2"), ("nli-bart-large-mnli-win", "nli-bart-large-mnli"),
               ("chat-gemma-3-1b-k2", "letter-gemma-3-1b"), ("chat-qwen3-0.6b-k2", "letter-qwen3-0.6b")] + [(n, "nli-deberta-v3-large-zs2") for n in NEW if not n.startswith("nli-deberta")]
REF = ["crivo-17m", "crivo-32m", "crivo-68m", "crivo-150m", "crivo-400m", "nli-deberta-v3-large-zs2", "nli-bart-large-mnli", "letter-gemma-3-1b"]


ORIG = {"nli-bart-large-mnli-win": "nli-bart-large-mnli", "chat-gemma-3-1b-k2": "letter-gemma-3-1b",
        "chat-qwen3-0.6b-k2": "letter-qwen3-0.6b"}


def merge(res1, res5, bench, out):
    m = out / "merged" / bench
    m.mkdir(parents=True, exist_ok=True)
    srcs = [res1 / bench, res5 / "inf" / bench]
    for src in srcs:
        if not src.exists():
            continue
        for p in src.iterdir():
            if p.name.endswith((".jsonl", ".score.json")) and "rot4" not in p.name:
                q = m / p.name
                if q.is_symlink() or q.exists():
                    q.unlink()
                q.symlink_to(p.resolve())
    return m


def own(d, sub, metric, name):
    x = d["item_mode"][sub][metric]["own"].get(name)
    return None if x is None else {"value": x["value"], "ci95": x["ci95"]}


def pair(d, sub, metric, a, b):
    for p in d["item_mode"][sub][metric].get("pairs", []):
        if p["a"] == a and p["b"] == b:
            return {"diff": p["diff"], "ci95": p["ci95"], "excludes_0": p["excludes_0"]}
        if p["a"] == b and p["b"] == a:
            return {"diff": -p["diff"], "ci95": [-p["ci95"][1], -p["ci95"][0]], "excludes_0": p["excludes_0"]}
    return None


def f3(x):
    return "—" if not x else f"{x['value']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"


def fd(x):
    return "—" if not x else f"{x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]" + ("*" if x["excludes_0"] else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res1", required=True); ap.add_argument("--res5", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bench", nargs="+", default=["s1", "btzsc"]); ap.add_argument("--skip_extract", action="store_true")
    ap.add_argument("--req", default=str(EXP / "stats" / "gpu1" / "req")); ap.add_argument("--ext", default=str(EXP / "stats" / "gpu1" / "ext"))
    a = ap.parse_args()
    res1, res5, out = Path(a.res1), Path(a.res5), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pb.LABEL.update(NEW)
    pb.BASELINES.extend([n for n in NEW if n not in pb.BASELINES])
    _pairs = pb.pairs   # paired_bootstrap pairs each Crivo with each baseline; add new-vs-old baseline pairs (same draws)
    pb.pairs = lambda names: _pairs(names) + [(x, y) for x, y in EXTRA_PAIRS if x in names and y in names]
    T = {"systems": {}, "s1": {}, "btzsc": {}}
    for bench in a.bench:
        m = merge(res1, res5, bench, out)
        items = out / "item" / bench
        if not a.skip_extract:
            if bench == "s1":
                pb.extract(NS(bench="s1", requests=f"{a.req}/s1_all.jsonl", data=f"{a.ext}/s1arena_data", code=f"{a.ext}/s1arena_code",
                              res=str(m), out=str(items)))
                pb.s1(NS(res=str(m), contam=str(EXP / "audit_r1" / "s1arena_contamination.json"), items=str(items), out=str(out / "s1.json")))
            else:
                pb.extract(NS(bench="btzsc", requests=f"{a.req}/btzsc_full.jsonl", res=str(m), out=str(items)))
                pb.btzsc(NS(res=str(m), contam=str(EXP / "audit_r1" / "btzsc_contamination.json"), items=str(items), out=str(out / "btzsc.json")))
        d = json.load(open(out / f"{bench}.json"))
        subs = ("all", "unseen", "seen") if bench == "s1" else ("all22", "unseen4", "seen18")
        unans = d.get("unanswered_questions") or d.get("unanswered") or {}
        for n in NEW:
            if not (m / f"{n}.score.json").exists():
                continue
            row = {"label": NEW[n], "unanswered_questions": unans.get(n)}
            for sub in subs:
                row[sub] = {met: own(d, sub, met, n) for met in ("macro", "pooled", "ece10", "brier")}
                row[sub]["vs"] = {r: pair(d, sub, "macro", n, r) for r in REF}
            T[bench][n] = row
    # census, latency, throughput
    for p in sorted((res5 / "counts").glob("*.json")) if (res5 / "counts").exists() else []:
        c = json.load(open(p)); T["systems"].setdefault(p.stem, {})["census"] = {k: c.get(k) for k in ("requests", "questions", "requests_by_class", "cost_multiplier")}
    for p in sorted((res5 / "e6").glob("*.gpu.json")) if (res5 / "e6").exists() else []:
        e = json.load(open(p)); T["systems"].setdefault(p.name[:-9], {})["latency_gpu"] = {k: e.get(k) for k in ("median_ms", "p95_ms", "mean_ms", "n", "skipped", "throughput_req_s", "peak_mem_gb")}
    for p in sorted((res5 / "tp").glob("*.json")) if (res5 / "tp").exists() else []:
        T["systems"].setdefault("throughput_" + p.stem, {})["batched"] = json.load(open(p))["runs"]
    json.dump(T, open(out / "tables5.json", "w"), indent=1)
    L = ["# GPU-5 comparator rows (item-level paired bootstrap, B = 2,000; * = CI excludes 0)", ""]
    for bench, subs in (("s1", ("all", "unseen")), ("btzsc", ("all22", "unseen4"))):
        if not T[bench]:
            continue
        L += [f"## {bench}: macro accuracy (S1) / macro-F1 (BTZSC) with 95% CI; difference = system - reference", "",
              "| System | " + " | ".join(subs) + " | unanswered q | vs Crivo-68M (" + subs[1] + ") | vs Crivo-150M v2 (" + subs[1] + ") | vs DeBERTa zs-v2, or own original (" + subs[1] + ") |",
              "|---|" + "---|" * (len(subs) + 4)]
        for n, r in T[bench].items():
            L.append(f"| {r['label']} | " + " | ".join(f3(r[s]['macro']) for s in subs) + f" | {r['unanswered_questions']} | "
                     + " | ".join(fd(r[subs[1]]["vs"].get(x)) for x in ("crivo-68m", "crivo-150m", ORIG.get(n, "nli-deberta-v3-large-zs2"))) + " |")
        L.append("")
    (out / "tables5.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
