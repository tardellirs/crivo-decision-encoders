"""Exact contamination check: every training question vs every selected suite question (normalized state +
instructions). Prints matches per source and per benchmark.

    python final_contam_check.py mix_v1.train.jsonl.gz mix_v2c.train.jsonl.gz mix_v3.train.jsonl.gz
"""
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1] / "kit/suite-0.3"
_n = re.compile(r"[^0-9a-z]+")


def norm(x):
    s = x if isinstance(x, str) else json.dumps(x, sort_keys=True, ensure_ascii=False)
    return _n.sub(" ", s.lower()).strip()


def key(state, instr):
    return hashlib.blake2b((norm(state) + "||" + norm(instr)).encode(), digest_size=10).digest()


suite = {}
for f in sorted(SUITE.glob("*rows*.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        r = json.loads(line)
        cid = (r.get("_evaluation") or {}).get("catalog_id", f.stem)
        for q in (r.get("questions") or {}).values():
            suite[key(r.get("state"), q.get("instructions"))] = cid
print("suite questions", len(suite))
hits, per = Counter(), Counter()
for path in sys.argv[1:]:
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        k = key(r.get("state"), r.get("instructions"))
        if k in suite:
            hits[r["src"]] += 1
            per[suite[k]] += 1
print("matches by training source:", dict(hits))
print("matches by suite benchmark:", dict(per))
