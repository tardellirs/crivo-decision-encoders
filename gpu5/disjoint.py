"""Row-level overlap of training rows with the evaluation sets (GPU-5, J-fresh; README §20).

Same matcher as the contamination audit (common/contam.py, revision 1: exact / substr / 8-gram containment, the same
normalization), but it keeps the TRAINING ROW INDEX of every hit, so rows can be dropped or counted per subset.
Targets = the evaluation requests the reader study is scored on: pub15, btzsc500, s1_60 and E4 orig.

Target texts: see targets_of (every state leaf of >= 5 words that belongs to one evaluation request only).
A row "hits" when, for some target: exact match (target >= 5 words), contiguous substring (5-7-word target), or
8-gram containment >= 0.8 (contam.py's `any`). Exact matches of < 5-word targets are reported apart (`short_exact`)
and never used to drop a row (as in the audit: weak evidence).

    PYTHONHASHSEED=0 python disjoint.py --evalsets pub15.jsonl btzsc500.jsonl s1_60.jsonl e4_orig.jsonl \
        --train rows.jsonl.gz [--index_file idx.json] --out hits.json [--limit N] [--workers 4]

--index_file: JSON list of row indices of --train to scan (default: all); hits report those indices.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import contam as C  # noqa: E402


def strings(o, out):
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            strings(v, out)
    elif isinstance(o, list):
        for v in o:
            strings(v, out)


def targets_of(paths, limit=0, min_words=5):
    """Every string leaf of a request state with >= min_words words is a target (item-specific texts), except texts
    that occur in two or more DIFFERENT evaluation requests (shared contexts or templates, e.g. a tool catalog or a
    fixed rubric line): those say nothing about one test item and would flag unrelated rows. Instructions are not
    targets (they are task templates shared with the training split of the same task)."""
    raw, owners = [], {}
    for p in paths:
        tag = Path(p).stem
        with open(p) as f:
            for i, l in enumerate(f):
                if limit and i >= limit:
                    break
                r = json.loads(l)
                st = r["state"]
                if isinstance(st, str):
                    try:
                        st = json.loads(st)
                    except ValueError:
                        pass
                ss = []
                strings(st, ss)
                mine = set()
                for s in ss:
                    n = C.norm(s)
                    if len(n.split()) < min_words or n in mine:
                        continue
                    mine.add(n)
                    raw.append({"bench": tag, "ds": tag, "id": r["id"], "text": s, "_n": n})
                    owners.setdefault(n, set()).add(r["id"])
    out = [t for t in raw if len(owners[t["_n"]]) == 1]
    for t in out:
        del t["_n"]
    targets_of.shared = len(raw) - len(out)
    return out


def _scan(chunk):
    rows = []
    for idx, line in chunk:
        for ti, kind, val, src, _ in C.scan((str(idx), [line])):
            if kind == "contain" and val < 0.8:
                continue
            rows.append((idx, ti, kind, round(val, 3), src))
    return rows


def read_rows(path, keep=None, limit=0):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        n = 0
        for i, line in enumerate(f):
            if keep is not None and i not in keep:
                continue
            yield i, line
            n += 1
            if limit and n >= limit:
                break


def run(evalsets, train, index=None, workers=4, limit=0, target_limit=0, log=print):
    t0 = time.time()
    for g in (C.T_TEXT, C.T_DS, C.GRAMS, C.NGR, C.EXACT, C.SHORT, C.T_WORDS):   # contam.build appends to module globals
        g.clear()
    tg = targets_of(evalsets, target_limit)
    C.build(tg)
    log(f"targets {len(tg)} (shared texts dropped: {targets_of.shared}) built in {time.time() - t0:.0f}s; grams {len(C.GRAMS)}")
    keep = set(index) if index is not None else None
    hits = []
    batch, chunks = [], []

    def chunked():
        cur = []
        for x in read_rows(train, keep, limit):
            cur.append(x)
            if len(cur) >= 500:
                yield cur
                cur = []
        if cur:
            yield cur
    n = 0
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for h in pool.imap(_scan, chunked(), chunksize=4):
                hits += h; n += 500
    else:
        for ch in chunked():
            hits += _scan(ch); n += len(ch)
    log(f"scanned ~{n} rows in {time.time() - t0:.0f}s; hit lines {len(hits)}")
    short = [t for t in range(len(tg)) if len(C.T_WORDS[t]) < C.S]
    short = set(short)
    drop, per_set, short_exact, examples = set(), Counter(), Counter(), defaultdict(list)
    seen_pair = set()
    for idx, ti, kind, val, src in hits:
        if kind == "exact" and ti in short:
            short_exact[tg[ti]["ds"]] += 1
            continue
        drop.add(idx)
        if (idx, tg[ti]["ds"]) not in seen_pair:
            seen_pair.add((idx, tg[ti]["ds"])); per_set[tg[ti]["ds"]] += 1
        if len(examples[tg[ti]["ds"]]) < 5:
            examples[tg[ti]["ds"]].append({"row": idx, "target": tg[ti]["id"], "kind": kind, "val": val, "src": src})
    targets_hit = defaultdict(set)
    for idx, ti, kind, val, src in hits:
        if not (kind == "exact" and ti in short):
            targets_hit[tg[ti]["ds"]].add(tg[ti]["id"])
    return {"targets": len(tg), "shared_texts_dropped": targets_of.shared, "targets_by_set": dict(Counter(t["ds"] for t in tg)), "rows_hit": sorted(drop),
            "n_rows_hit": len(drop), "rows_hit_by_set": dict(per_set), "targets_hit_by_set": {k: len(v) for k, v in targets_hit.items()},
            "short_exact_by_set": dict(short_exact), "examples": examples, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evalsets", nargs="+", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--index_file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target_limit", type=int, default=0)
    a = ap.parse_args()
    index = json.load(open(a.index_file)) if a.index_file else None
    res = run(a.evalsets, a.train, index, a.workers, a.limit, a.target_limit)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows_hit", "examples")}))


if __name__ == "__main__":
    main()
