#!/usr/bin/env python3
"""Firewall for the Crivo-400M source/rewrite blocks (pareto/data/new400/src/{sister,exact,teacher,docs,code}).

A training row is dropped if any normalized text leaf (>= 25 chars; long texts also by sentence, as in
pareto/data/dedup.py) or its whole normalized state equals a leaf/state of:
  1. the suite pools (pareto/data/suite_leaves.pkl; pool templates excluded there),
  2. the 0.3 suite rows (pareto/kit/suite-0.3/*rows*.jsonl.gz), leaves in <= 20 rows (as dedup.py),
  3. the new-domains battery (pareto/data/nd_battery/*.jsonl.gz, Akita cases included),
  4. the SS-dev panel (pareto/data/ss_dev/*.jsonl.gz);
  for 3-4, leaves in > 40 items are the panels' own templates and are not used.
Then splits a small dev set (~2k rows, stratified by src) and writes firewall.txt and stats.json.

    python3 -I firewall.py
"""
import gzip
import json
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
DATA = SRC.parents[1]
sys.path.insert(0, str(DATA))
import dedup  # noqa: E402

BLOCKS = ["sister", "exact", "teacher", "docs", "code"]
LICENSE = {
    "sister/vast": "CC BY 3.0 (ibm-research/argument_quality_ranking_30k)",
    "sister/finentity": "MIT (SEntFiN 1.0, local copy already used in the 150M)",
    "sister/ragtruth": "CC BY 4.0 (galileo-ai/ragbench; configs covidqa, delucionqa, emanual, expertqa, hagrid, techqa — no msmarco/hotpotqa)",
    "sister/when2call": "Apache-2.0 (NousResearch/hermes-function-calling-v1) + CC BY 4.0 (MadeAgents/xlam-irrelevance-7.5k)",
    "sister/bfcl": "Apache-2.0 (NousResearch/hermes-function-calling-v1)",
    "sister/banking77": "CDLA-Sharing-1.0 (bitext retail-banking; accepted for training 2026-10-12)",
    "sister/clinc150": "CDLA-Sharing-1.0 (bitext retail-ecommerce; accepted for training 2026-10-12)",
    "sister/contractnli": "CC BY 4.0 (theatticusproject/cuad, CUAD_v1.json)",
    "sister/nli4ct": "generated here (gen_tables)",
    "sister/home": "generated (ss_dev generator, seed 4004, all fixed strings rewritten)",
    "exact": "train splits of the public benchmarks' sources, as in pareto/data/public_train (licenses per source, see public_train.stats.json)",
    "teacher": "Apache-2.0 (github.com/Mapika/decider teacher_data @ d6fc522; labels by open Qwen 27B models)",
    "docs": "apache-2.0 (davidheineman/consumer-finance-complaints-large; CFPB narratives, US government works)",
    "code": "MIT (bigcode/commitpackft, data/go; rows carry permissive licenses)",
}


def eval_index():
    idx = pickle.load(open(DATA / "suite_leaves.pkl", "rb"))
    L = {"suite_pool": idx["leaves"]}
    S = {"suite_pool": idx["states"]}
    groups = {"suite_rows": sorted((DATA.parent / "kit/suite-0.3").glob("*rows*.jsonl.gz")),
              "nd_battery": sorted((DATA / "nd_battery").glob("*.jsonl.gz")),
              "ss_dev": sorted((DATA / "ss_dev").glob("*.jsonl.gz"))}
    max_df = {"suite_rows": dedup.MAX_DF, "nd_battery": 40, "ss_dev": 40}  # template/boilerplate leaves are not items
    for g, files in groups.items():
        df, ss = Counter(), set()
        for f in files:
            for line in gzip.open(f, "rt"):
                r = json.loads(line)
                qs = list((r.get("questions") or {}).values())
                for l in dedup.row_leaves(r.get("state"), qs):
                    df[dedup.h(l)] += 1
                st = r.get("state")
                stn = dedup.norm(st if isinstance(st, str) else json.dumps(st, sort_keys=True))
                if len(stn) >= dedup.MIN_LEN:
                    ss.add(dedup.h(stn))
        ls = {k for k, c in df.items() if c <= max_df[g]}
        L[g], S[g] = ls, ss
        print(g, len(files), "files", len(ls), "leaves", len(ss), "states", flush=True)
    return L, S


def main():
    L, S = eval_index()
    rng = random.Random(4300)
    report = []
    stats = {"blocks": {}, "by_src": {}, "dev_by_src": {}, "licenses": LICENSE}
    dev = []
    drop_by = defaultdict(Counter)
    examples = {}
    for b in BLOCKS:
        for f in sorted((SRC / b).glob("*.jsonl.gz")):
            kept = []
            for line in gzip.open(f, "rt"):
                r = json.loads(line)
                st = r.get("state")
                stn = dedup.norm(st if isinstance(st, str) else json.dumps(st, sort_keys=True))
                hit = None
                if len(stn) >= dedup.MIN_LEN:
                    hs = dedup.h(stn)
                    hit = next((g for g in S if hs in S[g]), None)
                if not hit:
                    for l in dedup.row_leaves(st, [r]):
                        hl = dedup.h(l)
                        g = next((g for g in L if hl in L[g]), None)
                        if g:
                            hit = g
                            examples.setdefault((f.name, g), l[:140])
                            break
                if hit:
                    drop_by[f.name][hit] += 1
                else:
                    kept.append(r)
            # dev split: ~2.5% per src, at most 150
            per = defaultdict(list)
            for r in kept:
                per[r["src"]].append(r)
            train = []
            for s, lst in per.items():
                rng.shuffle(lst)
                k = min(150, max(1, len(lst) // 40))
                dev += lst[:k]
                train += lst[k:]
                stats["by_src"][s] = len(lst) - k
                stats["dev_by_src"][s] = k
            rng.shuffle(train)
            with gzip.open(f, "wt", encoding="utf-8") as fo:
                for r in train:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats["blocks"].setdefault(b, 0)
            stats["blocks"][b] += len(train)
            report.append(f"{b}/{f.name}: kept {len(train)} train + {len(kept) - len(train)} dev; dropped {sum(drop_by[f.name].values())} {dict(drop_by[f.name])}")
    with gzip.open(SRC / "dev_src400.jsonl.gz", "wt", encoding="utf-8") as fo:
        for r in dev:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["dev_rows"] = len(dev)
    stats["train_rows"] = sum(stats["blocks"].values())
    with open(SRC / "firewall.txt", "w") as fo:
        fo.write(__doc__ + "\n")
        fo.write("\n".join(report) + "\n\nexample matched leaves (file, index):\n")
        for (fn, g), l in sorted(examples.items()):
            fo.write(f"  {fn} [{g}] {l}\n")
        fo.write(f"\ntrain rows {stats['train_rows']}, dev rows {len(dev)}\n")
    json.dump(stats, open(SRC / "stats.json", "w"), indent=1, ensure_ascii=False)
    print("\n".join(report))
    print("train", stats["train_rows"], "dev", len(dev))


if __name__ == "__main__":
    main()
