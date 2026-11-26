"""Drop training rows that share text with any Decision Index public test request.

    python dedup.py index --suite ../kit/work/artifacts/benchmark-suite --out suite_leaves.pkl
    python dedup.py filter --leaves suite_leaves.pkl --inp mix.jsonl.gz --out mix.clean.jsonl.gz

A "leaf" is any string inside state / instructions / option descriptions, normalized (lowercase, alnum only).
Leaves shorter than 25 characters and leaves that occur in more than 20 suite requests (templates) are ignored.
A training row is dropped if any of its leaves is a suite leaf, or if its normalized state equals a suite state.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

MIN_LEN = 25
MAX_DF = 20
_norm = re.compile(r"[^0-9a-z]+")


def norm(s: str) -> str:
    return _norm.sub(" ", s.lower()).strip()


def h(s: str) -> bytes:
    return hashlib.blake2b(s.encode(), digest_size=8).digest()


def leaves(x, out):
    if isinstance(x, str):
        s = x
        if s[:1] in "[{":
            try:
                leaves(json.loads(s), out)
                return out
            except Exception:
                pass
        n = norm(s)
        if len(n) >= MIN_LEN:
            out.add(n)
            # long texts: also index sentences so partial copies are caught
            if len(n) > 200:
                for part in re.split(r"(?<=[.!?])\s+", s):
                    p = norm(part)
                    if len(p) >= 40:
                        out.add(p)
    elif isinstance(x, dict):
        for v in x.values():
            leaves(v, out)
    elif isinstance(x, list):
        for v in x:
            leaves(v, out)
    return out


def row_leaves(state, questions_or_rows):
    out = set()
    leaves(state, out)
    for q in questions_or_rows:
        leaves(q.get("instructions"), out)
        crit = q.get("criteria")
        if isinstance(crit, dict):
            leaves(list(crit.values()), out)
        elif isinstance(crit, list):
            leaves(crit, out)
    return out


def build_index(suite_dir: str, out: str):
    files = sorted(Path(suite_dir).rglob("*rows*.jsonl.gz"))
    df = Counter()
    states = set()
    n = 0
    for f in files:
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            n += 1
            ls = row_leaves(r.get("state"), list((r.get("questions") or {}).values()))
            for l in ls:
                df[h(l)] += 1
            st = norm(json.dumps(r.get("state"), sort_keys=True) if not isinstance(r.get("state"), str) else r["state"])
            if len(st) >= MIN_LEN:
                states.add(h(st))
        print(f, n, flush=True)
    keep = {k for k, c in df.items() if c <= MAX_DF}
    pickle.dump({"leaves": keep, "states": states, "files": [str(f) for f in files]}, open(out, "wb"))
    print(f"requests {n:,}  leaves {len(keep):,} (templates dropped {len(df) - len(keep):,})  states {len(states):,}")


def filter_rows(leaves_path: str, inp: str, out: str):
    idx = pickle.load(open(leaves_path, "rb"))
    L, S = idx["leaves"], idx["states"]
    kept = dropped = 0
    by_src = defaultdict(lambda: [0, 0])
    with gzip.open(out, "wt") as fo:
        for line in gzip.open(inp, "rt"):
            r = json.loads(line)
            st = r.get("state")
            stn = norm(json.dumps(st, sort_keys=True) if not isinstance(st, str) else st)
            ls = row_leaves(st, [r])
            bad = (len(stn) >= MIN_LEN and h(stn) in S) or any(h(l) in L for l in ls)
            by_src[r.get("src", "?")][1 if bad else 0] += 1
            if bad:
                dropped += 1
            else:
                kept += 1
                fo.write(line)
    print(f"kept {kept:,} dropped {dropped:,}")
    for s, (k, d) in sorted(by_src.items(), key=lambda x: -x[1][1]):
        if d:
            print(f"  {s}: dropped {d} of {k + d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index"); a.add_argument("--suite", required=True); a.add_argument("--out", required=True)
    b = sub.add_parser("filter"); b.add_argument("--leaves", required=True); b.add_argument("--inp", required=True); b.add_argument("--out", required=True)
    x = ap.parse_args()
    build_index(x.suite, x.out) if x.cmd == "index" else filter_rows(x.leaves, x.inp, x.out)
