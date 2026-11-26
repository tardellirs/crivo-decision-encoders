#!/usr/bin/env python3
"""Pre-submission contamination audit of the final Crivo-400M mixes (as uploaded to the GPU).

Two passes over mix400_s{1,2,3}.{train,dev}.jsonl.gz:
  rule    — the production firewall of make_mix400.load_firewall (suite item / distinctive state / long passage,
            plus the strict leaf rule against our panels); any hit here is a leak the mix builder missed;
  strict  — report only: rows with a text leaf >= 25 chars that occurs in <= 20 suite-0.3 test rows (the rule that
            caught the API-Bank overlap), counted per src with examples, for manual review.
The exact per-question check is final_contam_check.py (run separately).

    python3 audit400.py > ../runs/audit400.txt
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
import make_mix400  # noqa: E402

MIXES = [f"mix400_s{s}.{p}.jsonl.gz" for s in (1, 2, 3) for p in ("train", "dev")]


def main():
    hit = make_mix400.load_firewall()
    import importlib.util
    spec = importlib.util.spec_from_file_location("fw400b", make_mix400.SRC400 / "build" / "firewall.py")
    fw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fw)
    dedup = fw.dedup
    L, _ = fw.eval_index()
    strict = L["suite_rows"]
    print(f"strict suite-leaf index: {len(strict)} leaves", flush=True)

    rule, rule_ex = Counter(), defaultdict(list)
    st_src, st_ex, tot_src = Counter(), defaultdict(list), Counter()
    for m in MIXES:
        n = 0
        with gzip.open(D / m, "rt") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                src = r.get("src", "?")
                tot_src[src] += 1
                n += 1
                why = hit(r)
                if why:
                    rule[(m, src, why)] += 1
                    if len(rule_ex[why]) < 5:
                        rule_ex[why].append((m, src, json.dumps(r.get("state"), ensure_ascii=False)[:300]))
                for l in dedup.row_leaves(r.get("state"), [r]):
                    if dedup.h(l) in strict:
                        st_src[src] += 1
                        if len(st_ex[src]) < 3:
                            st_ex[src].append((m, l[:200]))
                        break
        print(f"{m}: {n} rows", flush=True)

    print("\n== production rule hits (should be 0) ==")
    print(sum(rule.values()))
    for k, v in rule.most_common(40):
        print(v, *k)
    for why, ex in rule_ex.items():
        for e in ex:
            print("  ex", why, e)
    print("\n== strict suite-leaf hits by src (report only) ==")
    print(sum(st_src.values()), "rows")
    for s, v in st_src.most_common(60):
        print(f"{v:7d} / {tot_src[s]:7d}  {s}")
        for e in st_ex[s]:
            print("     ", e)


if __name__ == "__main__":
    main()
