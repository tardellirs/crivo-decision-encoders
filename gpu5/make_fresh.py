"""J-fresh training rows (GPU-5, README §20): sub150k plus 350,000 DISTINCT new rows of the same stage-1 mix.

Rule (pre-registered 2026-11-26, deterministic):
  1. R = the non-empty lines of mix400_s1.train.jsonl.gz (638,306 rows; firewalled v2 stage-1 data, the source of
     sub150k). S150 = make_subset.py's sample: random.Random(2026).sample(range(len(R)), 150000) (checked here against
     the shipped sub150k file, row by row).
  2. Candidates = R minus S150, in sorted order, shuffled with random.Random(2027).
  3. Every candidate in the first N_NEW + MARGIN is checked against the evaluation sets (disjoint.py: pub15, btzsc500,
     s1_60, E4 orig; exact / substr / 8-gram containment >= 0.8 on item-specific state leaves). Hitting rows are
     dropped. NEW = the first N_NEW surviving candidates. (S150 is checked the same way and only reported: it is P's
     and J-comp's data and is not changed.)
  4. J-fresh rows = S150 + NEW, shuffled with random.Random(2028). Teacher logits (Crivo-400M, mix400_s1.t400.npz)
     re-indexed exactly as make_subset.py does; the gold-only source list is unchanged.
  With N_NEW = 350,000 the file has 500,000 rows (3.33x sub150k). J-fresh trains --epochs 1 --max_steps N_s (P's step
  count per seed), so it reads ~97% of these rows ONCE: about as many question-visits as J-comp, none repeated.

Memory: the gzip is streamed once into an uncompressed temporary file with line offsets; rows are then read by seek.

    python make_fresh.py --train mix400_s1.train.jsonl.gz --teacher mix400_s1.t400.npz --sub150k sub150k.jsonl.gz \
        --evalsets pub15.jsonl btzsc500.jsonl s1_60.jsonl e4_orig.jsonl --out_dir fresh/ [--n_new 350000] [--workers 1]
Outputs in --out_dir: fresh500k.jsonl.gz, fresh500k.t400.npz, fresh_index.json (original row index per output row),
fresh_summary.json (composition, overlap counts of S150 and of the candidates, dropped rows), disjoint_*.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disjoint  # noqa: E402


def spool(train_gz, tmp):
    """Decompress the non-empty lines (make_subset.py's `if l.strip()`) into tmp; return byte offsets."""
    offs = []
    with gzip.open(train_gz, "rt") as f, open(tmp, "w") as g:
        pos = 0
        for l in f:
            if not l.strip():
                continue
            if not l.endswith("\n"):
                l += "\n"
            offs.append(pos)
            b = len(l.encode())
            g.write(l); pos += b
        offs.append(pos)
    return offs


def line_at(fh, offs, i):
    fh.seek(offs[i]); return fh.read(offs[i + 1] - offs[i]).decode()


def write_index_file(path, idx):
    json.dump(sorted(idx), open(path, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--teacher", required=True)
    ap.add_argument("--sub150k", required=True, help="the shipped sub150k.jsonl.gz, to verify step 1")
    ap.add_argument("--evalsets", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n150", type=int, default=150000); ap.add_argument("--seed150", type=int, default=2026)
    ap.add_argument("--n_new", type=int, default=350000); ap.add_argument("--margin", type=int, default=15000)
    ap.add_argument("--seed_cand", type=int, default=2027); ap.add_argument("--seed_shuffle", type=int, default=2028)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit_rows", type=int, default=0, help="dry runs: use only the first N rows of R (no sub150k check)")
    ap.add_argument("--skip_s150_check", action="store_true", help="dry runs: do not scan S150 for the report")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = tempfile.NamedTemporaryFile(prefix="mix_s1_", suffix=".jsonl", dir=out, delete=False).name
    try:
        offs = spool(a.train, tmp)
        N = len(offs) - 1
        print(f"R: {N} rows spooled in {time.time() - t0:.0f}s", flush=True)
        z = np.load(a.teacher); logits, toffs = z["logits"], z["offsets"]
        assert len(toffs) - 1 == N, (len(toffs), N)
        if a.limit_rows:
            N = min(N, a.limit_rows)
        idx150 = random.Random(a.seed150).sample(range(N), min(a.n150, N))
        fh = open(tmp, "rb")
        if not a.limit_rows:   # 1. S150 must be the shipped sub150k, row by row
            with gzip.open(a.sub150k, "rt") as f:
                k = 0
                for k, l in enumerate(x for x in f if x.strip()):
                    l = l if l.endswith("\n") else l + "\n"
                    assert l == line_at(fh, offs, idx150[k]), f"sub150k row {k} differs"
                assert k + 1 == len(idx150), (k + 1, len(idx150))
            print("S150 == shipped sub150k (all rows, in order)", flush=True)
        s150 = set(idx150)
        rest = [i for i in range(N) if i not in s150]
        random.Random(a.seed_cand).shuffle(rest)
        cand = rest[:a.n_new + a.margin]
        log = lambda m: print(m, flush=True)
        # 3. overlap of the candidates (dropped) and of S150 (reported only), with the same matcher
        write_index_file(out / "cand_index.json", cand)
        dj_c = disjoint.run(a.evalsets, tmp, cand, a.workers, log=log)
        json.dump({k: v for k, v in dj_c.items()}, open(out / "disjoint_candidates.json", "w"), indent=1)
        drop = set(dj_c["rows_hit"])
        new = [i for i in cand if i not in drop][:a.n_new]
        assert len(new) == a.n_new or a.limit_rows, (len(new), a.n_new, "raise --margin")
        dj_s = None
        if not a.skip_s150_check:
            dj_s = disjoint.run(a.evalsets, tmp, idx150, a.workers, log=log)
            json.dump(dj_s, open(out / "disjoint_s150.json", "w"), indent=1)
        # 4. J-fresh = S150 + NEW, shuffled; teacher re-indexed as make_subset.py
        fresh = idx150 + new
        random.Random(a.seed_shuffle).shuffle(fresh)
        tag = f"fresh{len(fresh) // 1000}k"
        out_l, out_o, src = [], [0], Counter()
        h = hashlib.md5()
        with open(out / f"{tag}.jsonl.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as g:
            for i in fresh:
                l = line_at(fh, offs, i)
                g.write(l.encode()); h.update(l.encode())
                seg = logits[toffs[i]:toffs[i + 1]]
                out_l.append(seg); out_o.append(out_o[-1] + len(seg))
                src[json.loads(l).get("src", "?").split("/")[0]] += 1
        np.savez(out / f"{tag}.t400.npz", logits=np.concatenate(out_l) if out_l else logits[:0],
                 offsets=np.array(out_o, dtype=toffs.dtype))
        json.dump(fresh, open(out / "fresh_index.json", "w"))
        s150_in = sum(1 for i in fresh if i in s150)
        summ = {"rows": len(fresh), "from_sub150k": s150_in, "new_rows": len(fresh) - s150_in, "of_R": N,
                "seeds": {"s150": a.seed150, "candidates": a.seed_cand, "shuffle": a.seed_shuffle},
                "candidates_scanned": len(cand), "candidates_dropped": len(drop),
                "candidates_hits_by_set": dj_c["rows_hit_by_set"], "candidates_targets_hit_by_set": dj_c["targets_hit_by_set"],
                "s150_rows_hit": None if dj_s is None else dj_s["n_rows_hit"],
                "s150_hits_by_set": None if dj_s is None else dj_s["rows_hit_by_set"],
                "s150_targets_hit_by_set": None if dj_s is None else dj_s["targets_hit_by_set"],
                "rate_s150": None if dj_s is None else dj_s["n_rows_hit"] / max(1, len(idx150)),
                "rate_candidates": len(drop) / max(1, len(cand)),
                "src_prefix": dict(src.most_common()), "content_md5_uncompressed": h.hexdigest(),
                "seconds": round(time.time() - t0, 1)}
        json.dump(summ, open(out / "fresh_summary.json", "w"), indent=1)
        print(json.dumps(summ), flush=True)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


if __name__ == "__main__":
    main()
