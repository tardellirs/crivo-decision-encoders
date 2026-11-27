"""Name-level exposure audit of the GPU-5 comparators (README §20, block 3; R1.4 "the same contamination audit").

What is knowable: each comparator's DECLARED training sources (gpu5/comparator_sources.json, from its card or dataset
repo). This script matches those names against the 22 BTZSC datasets and the source tokens of the 209 S1-Arena tasks
(the same tokens s1arena/classify.py matches our own mixes with). A match = the comparator declares training data from
a source of that dataset/task ("named exposure"; it says nothing about test items). Comparators that publish no
dataset-level list (ModernBERT-Large-Instruct: FLAN collection; UniMC: paper list) are reported UNKNOWN, never clean.
Row-level checks are possible only for Bekko (public dataset; command in gpu5/README.md) and are not run here.

    python3 gpu5/audit_comparators.py --out gpu5/audit_comparators.json  (+ .md)
"""
import argparse
import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
BT_ALIAS = {  # extra names per BTZSC dataset key (the key itself is always matched); generic words are avoided on purpose
    "amazonpolarity": ["amazon_polarity"], "appreviews": ["app_reviews"], "yelpreviews": ["yelp_review", "yelp_polarity"],
    "rottentomatoes": ["rotten_tomatoes"], "financialphrasebank": ["financial_phrasebank"], "emotiondair": ["dair-ai/emotion", "dair_emotion"],
    "empathetic": ["empathetic_dialogues"], "banking77": [], "massive": ["amazon_massive"], "agnews": ["ag_news"],
    "yahootopics": ["yahoo_answers"], "trueteacher": [], "manifesto": ["manifesto"], "capsotu": ["cap_sotu"],
    "biasframes_intent": ["social_bias_frames", "sbic"], "biasframes_offensive": ["social_bias_frames", "sbic"],
    "biasframes_sex": ["social_bias_frames", "sbic"], "wikitoxic_toxicaggregated": ["wiki_toxic", "jigsaw"],
    "wikitoxic_obscene": ["wiki_toxic", "jigsaw"], "wikitoxic_threat": ["wiki_toxic", "jigsaw"], "wikitoxic_insult": ["wiki_toxic", "jigsaw"]}


def match(src_names, keys, minlen=5):
    hits = set()
    ns = [norm(s) for s in src_names]
    for k in keys:
        kn = norm(k)
        if len(kn) < 4:
            continue
        for s in ns:
            if s == kn or (len(kn) >= minlen and kn in s) or (len(s) >= minlen and s in kn):
                hits.add(k)
    return hits


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(EXP / "gpu5" / "audit_comparators.json")); a = ap.parse_args()
    src = json.load(open(EXP / "gpu5" / "comparator_sources.json"))
    bt = json.load(open(EXP / "audit_r1" / "btzsc_contamination.json"))
    s1 = json.load(open(EXP / "audit_r1" / "s1arena_contamination.json"))
    unseen_bt = ["appreviews", "empathetic", "trueteacher", "capsotu"]
    out = {"_method": __doc__.strip().splitlines()[2], "comparators": {}}
    for name, c in src.items():
        if name.startswith("_"):
            continue
        r = {"models": c["models"], "content": c["content"], "provenance": c["provenance"], "licence_model": c.get("licence_model")}
        if not c["sources"]:
            r.update(status="UNKNOWN (no dataset-level list resolved)", btzsc_named=None, s1_named=None)
        else:
            btn = sorted(d for d in bt if match(c["sources"], [d.split("_")[0] if d.startswith(("biasframes", "wikitoxic")) else d] + BT_ALIAS.get(d, [])))
            s1n = sorted(t for t, v in s1.items() if match(c["sources"], v.get("source_tokens", [])))
            s1u = [t for t in s1n if s1[t]["class"] == "unseen"]
            r.update(status="named", btzsc_named=btn, btzsc_named_count=len(btn), btzsc_unseen4_named=[d for d in btn if d in unseen_bt],
                     s1_named_count=len(s1n), s1_named_in_crivo_unseen=len(s1u), s1_named=s1n)
        out["comparators"][name] = r
    Path(a.out).write_text(json.dumps(out, indent=1))
    L = ["# Comparator training-data exposure (name level; declared sources vs benchmark sources)", "",
         "| Comparator | declared data | BTZSC datasets named (of 22) | of them in Crivo's unseen-4 | S1 tasks named (of 209) | of them unseen for Crivo (of 143) |",
         "|---|---|---|---|---|---|"]
    for name, r in out["comparators"].items():
        if r["status"].startswith("UNKNOWN"):
            L.append(f"| {name} | {r['content'][:80]}... | unknown | unknown | unknown | unknown |")
        else:
            L.append(f"| {name} | {len(src[name]['sources'])} named sources | {r['btzsc_named_count']}: {', '.join(r['btzsc_named'])} | "
                     f"{', '.join(r['btzsc_unseen4_named']) or '0'} | {r['s1_named_count']} | {r['s1_named_in_crivo_unseen']} |")
    Path(a.out).with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
