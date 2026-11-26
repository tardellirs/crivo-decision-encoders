#!/usr/bin/env python3
"""Training mixes for the Crivo-400M (PLANO-CRIVO-400M, revisions of 2026-10-12/13), with the fine firewall applied to
EVERY row that enters (old blocks included: the API-Bank train split, for one, overlaps the test pool).

    python3 make_mix400.py                    # full build -> mix400_s{1,2,3}.{train,dev}.jsonl.gz + mix400.stats.json
    python3 make_mix400.py --sample 0.02      # quick test on ~2% of every block (writes mix400test_*)

Blocks (all unified training rows: type/state/instructions/criteria/target/src):
  stage 1  gen400 (code-generated spec/robustness/bias, oversampled x2), src400 (sister sources, capped+rewritten exact
           sources, Decider teacher data, CFPB, CommitPackFT), T2 invariance (rows derived from suite sources capped),
           T3 tasksource minus the 40 families reserved for evaluation (t3_reserved400.json), T1, procedural, and a
           reduced Bekko sample (subsets that are the source of a suite benchmark excluded; cap per subset).
  stage 2  tool selection + CLadder extras (suite-template home/finentity extras dropped), sister tool/contract/
           finance rows, gen400 x0.5, and a replay sample of stage 1.
  stage 3  long context: mix_v3 (suite-template extras dropped, pub/* capped) + every stage-1 candidate row longer
           than LONG_CHARS characters (moved, not duplicated).
Firewall (revised 2026-10-13, user goal = maximise the Decision Index score; training on the suite's sources and
templates is wanted): against the 0.3 TEST rows the rule is item-level (the board counts trained test items as wrong):
same state+instructions, same distinctive state, or a shared long passage (>= 120 chars, <= 3 test rows); against
OUR selection panels (new-domains battery incl. Akita, SS-dev) the strict leaf rule (state or any leaf >= 25 chars).
Pools / shared sources / shared templates are not a reason to drop. API-Bank stays out (train overlaps the test).
Exact sources: up to EXACT_CAP rows per source, the rewritten src400/exact rows plus the ORIGINAL-template rows of
public_train (as the 150M trained) to fill the cap (API-Bank excluded: its train split overlaps the test).
Deterministic (seeded); safe to re-run.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
SRC400 = D / "new400" / "src"
SRC_RE = re.compile(r'"src":\s*"([^"]+)"')
LONG_CHARS = 8500          # ~2,048 tokens of mixed JSON/English
BEKKO_CAP = 1200           # rows per Bekko subset in stage 1 (keeps stage 1 near ~650k for a ~3 h H100 epoch)
EXACT_CAP = 5000           # rows per suite source in stage 1: rewritten (src400/exact) + original template (public_train)
S3_PUB_CAP = 5000          # pub/<source> rows in the stage-3 long-context block
S3_SHORT_FRAC = 0.25       # fraction of the stage-3 (mix_v3) rows shorter than LONG_CHARS that are kept
PUB_EXCLUDED = {"pub/apibank"}  # API-Bank train split overlaps the 0.3 test pool (coordinator, 2026-10-13): kept out everywhere
N_T3_RESERVED = 40


def lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line if line.endswith("\n") else line + "\n"


def src_of(line):
    m = SRC_RE.search(line)
    return m.group(1) if m else "?"


def keep_frac(key, frac, salt):
    """Deterministic Bernoulli(frac) by hash, so re-runs pick the same rows."""
    if frac >= 1:
        return True
    hv = int(hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return hv < frac


def load_firewall():
    """-> hit(row): reason string or None.
    Suite (0.3 test rows; the board's rule is about trained TEST ITEMS, so source/template sharing is allowed):
      item     — same normalized state + question instructions as a test request;
      state    — same normalized state as a test request whose state is not shared by > 3 test requests;
      passage  — a state leaf >= 120 chars that occurs in <= 3 test requests (passages, documents, long texts).
    Our selection panels (new-domains battery incl. Akita, SS-dev): the strict leaf rule of the src400 firewall
    (normalized state or any text leaf >= 25 chars; panel template leaves shared by > 40 items excluded)."""
    spec = importlib.util.spec_from_file_location("fw400", SRC400 / "build" / "firewall.py")
    fw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fw)
    dedup = fw.dedup
    L, S = fw.eval_index()
    for g in ("suite_pool", "suite_rows"):  # replaced by the item-level suite rule below
        L.pop(g, None); S.pop(g, None)

    def stnorm(st):
        return dedup.norm(st if isinstance(st, str) else json.dumps(st, sort_keys=True))

    def item_key(st, qs):
        ins = sorted(dedup.norm(json.dumps(q.get("instructions"), sort_keys=True)) for q in qs)
        return dedup.h(stnorm(st) + "||" + "||".join(ins))

    st_df, long_df, items = Counter(), Counter(), set()
    for f in sorted((D.parent / "kit" / "suite-0.3").glob("*rows*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            qs = list((r.get("questions") or {}).values())
            items.add(item_key(r.get("state"), qs))
            stn = stnorm(r.get("state"))
            if len(stn) >= dedup.MIN_LEN:
                st_df[dedup.h(stn)] += 1
            sl = set(); dedup.leaves(r.get("state"), sl)
            for x in sl:
                if len(x) >= 120:
                    long_df[dedup.h(x)] += 1
    ST = {k for k, c in st_df.items() if c <= 3}
    LONG = {k for k, c in long_df.items() if c <= 3}
    print(f"suite test index: {len(items)} items, {len(ST)} distinctive states, {len(LONG)} long leaves", flush=True)

    def hit(r):
        st = r.get("state")
        if item_key(st, [r]) in items:
            return "suite_item"
        stn = stnorm(st)
        if len(stn) >= dedup.MIN_LEN:
            hs = dedup.h(stn)
            if hs in ST:
                return "suite_state"
            for g in S:
                if hs in S[g]:
                    return g
        sl = set(); dedup.leaves(st, sl)
        for x in sl:
            if len(x) >= 120 and dedup.h(x) in LONG:
                return "suite_passage"
        for l in dedup.row_leaves(st, [r]):
            hl = dedup.h(l)
            for g in L:
                if hl in L[g]:
                    return g
        return None
    return hit


def t3_reserved():
    p = D / "t3_reserved400.json"
    if p.exists():
        return set(json.load(open(p))["families"])
    cnt = Counter(src_of(l).split("/")[1] for l in lines(D / "t3_tasksource.clean.jsonl.gz"))
    elig = sorted((f for f, c in cnt.items() if c >= 60), key=lambda f: hashlib.sha1(f"t3res400:{f}".encode()).hexdigest())
    res = sorted(elig[:N_T3_RESERVED])
    json.dump({"families": res, "rule": f"first {N_T3_RESERVED} of the T3 families with >= 60 rows, ordered by "
               "sha1('t3res400:'+name); never trained on, used as an extra new-domains check"}, open(p, "w"), indent=1)
    return set(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=1.0, help="keep this fraction of every block (quick tests)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bekko_cap", type=int, default=BEKKO_CAP)
    a = ap.parse_args()
    prefix = a.out or ("mix400" if a.sample >= 1 else "mix400test")
    sample = a.sample
    bekko_ex = set()  # no subset excluded for being a benchmark's source (2026-10-13); test overlap goes by the firewall
    reserved = t3_reserved()
    hit = load_firewall()
    stats = {"stage1": Counter(), "stage2": Counter(), "stage3": Counter(), "dropped_firewall": Counter(),
             "dropped_rule": Counter(), "moved_long": Counter()}
    out = {s: {"train": gzip.open(D / f"{prefix}_{s}.train.jsonl.gz", "wt", encoding="utf-8"),
               "dev": gzip.open(D / f"{prefix}_{s}.dev.jsonl.gz", "wt", encoding="utf-8")}
           for s in ("s1", "s2", "s3")}
    seen = {"s1": set(), "s2": set(), "s3": set()}  # exact duplicates within a stage (replays across stages are intended)

    def emit(stage, line, block, dev=False, copies=1, check=True, allow_long_move=True):
        """Firewall, dedup, long-row routing; writes `copies` times (oversampling) to the stage's train or dev file."""
        r = json.loads(line)
        if check:
            g = hit(r)
            if g:
                stats["dropped_firewall"][f"{block}|{g}"] += 1
                return
        key = hashlib.sha1(json.dumps([r.get("state"), r.get("instructions"), r.get("criteria"), r.get("target")],
                                      sort_keys=True, ensure_ascii=False).encode()).digest()[:12]
        st = stage
        if allow_long_move and stage == "s1" and len(line) > LONG_CHARS:
            st = "s3"; stats["moved_long"][block] += 1
        if not dev:
            if key in seen[st] and copies == 1:
                stats["dropped_rule"][f"{block}|dup"] += 1
                return
            seen[st].add(key)
        part = "dev" if dev else "train"
        for _ in range(copies):
            out[st][part].write(line)
        stats[{"s1": "stage1", "s2": "stage2", "s3": "stage3"}[st] if not dev else "dev_" + st][block] += copies \
            if not dev else 1

    stats.update({"dev_s1": Counter(), "dev_s2": Counter(), "dev_s3": Counter()})

    # ---------------- stage 1
    for line in lines(D / "new400" / "gen400.train.jsonl.gz"):
        if keep_frac(line, sample, "gen"):
            emit("s1", line, "gen400", copies=2)
    for line in lines(D / "new400" / "gen400.dev.jsonl.gz"):
        if keep_frac(line, sample, "gend"):
            emit("s1", line, "gen400", dev=True)
    n_rewritten = Counter()
    for b in ("sister", "exact", "teacher", "docs", "code"):
        for f in sorted((SRC400 / b).glob("*.jsonl.gz")):
            for line in lines(f):
                if keep_frac(line, sample, b):
                    if b == "exact":
                        n_rewritten[src_of(line).split("/")[-1]] += 1
                    emit("s1", line, f"src400/{b}")
    # original-template rows of the suite's sources (public_train), filling each source up to EXACT_CAP
    avail = Counter(src_of(l) for l in lines(D / "public_train.jsonl.gz"))
    taken = Counter()
    for line in lines(D / "public_train.jsonl.gz"):
        s = src_of(line)
        if s in PUB_EXCLUDED:
            stats["dropped_rule"]["pub|apibank_overlaps_test"] += 1
            continue
        need = max(0, int((EXACT_CAP - n_rewritten[s.split("/")[-1]] / max(sample, 1e-9)) * sample)) if sample < 1 else \
            max(0, EXACT_CAP - n_rewritten[s.split("/")[-1]])
        if taken[s] >= need:
            continue
        if keep_frac(line, min(1.0, 1.15 * need / max(1, avail[s] * (1 if sample >= 1 else 1))), "pub"):
            taken[s] += 1
            emit("s1", line, "pub_original")
    if (SRC400 / "dev_src400.jsonl.gz").exists():
        for line in lines(SRC400 / "dev_src400.jsonl.gz"):
            if keep_frac(line, sample, "srcd"):
                emit("s1", line, "src400", dev=True)
    for line in lines(D / "t2_invariance.clean.jsonl.gz"):
        if keep_frac(line, sample, "t2"):
            emit("s1", line, "t2")
    for line in lines(D / "t3_tasksource.clean.jsonl.gz"):
        if src_of(line).split("/")[1] in reserved:
            stats["dropped_rule"]["t3|reserved"] += 1
            continue
        if keep_frac(line, sample, "t3"):
            emit("s1", line, "t3")
    for line in lines(D / "t1_perturb.clean.jsonl.gz"):
        if keep_frac(line, sample, "t1"):
            emit("s1", line, "t1")
    # procedural + Bekko from the 32M stage-1 mix (already deduplicated against the suite there; re-checked here)
    bcount = Counter()
    for line in lines(D / "mix32_s1.train.jsonl.gz"):
        s = src_of(line)
        if s.startswith("bekko/"):
            bcount[s] += 1
    bfrac = {s: min(1.0, a.bekko_cap / c) for s, c in bcount.items()}
    devb = 0
    for line in lines(D / "mix32_s1.train.jsonl.gz"):
        s = src_of(line)
        top = s.split("/")[0]
        if top == "proc":
            if keep_frac(line, sample, "proc"):
                emit("s1", line, "proc")
        elif top == "bekko":
            if s in bekko_ex:
                stats["dropped_rule"]["bekko|excluded_subset"] += 1
                continue
            if keep_frac(line, bfrac[s] * sample, "bekko"):
                if devb < 1000 * sample and keep_frac(line, 0.004, "bekkodev"):
                    emit("s1", line, "bekko", dev=True); devb += 1
                else:
                    emit("s1", line, "bekko")
    # ---------------- stage 2
    drop_extra = ()  # suite-template extras are allowed now (2026-10-13); test overlap goes by the firewall
    for line in lines(D / "mix32_s2.train.jsonl.gz"):
        s = src_of(line)
        if s.startswith("extra/"):
            if keep_frac(line, sample, "s2extra"):
                emit("s2", line, s.rsplit("/", 1)[0] if s.count("/") > 1 else s)
        elif s.startswith("pub/") and s not in PUB_EXCLUDED:
            if keep_frac(line, 0.5 * sample, "s2pub"):
                emit("s2", line, "pub_replay")
        elif s.startswith("bekko/") and s not in bekko_ex:
            if keep_frac(line, 0.25 * sample, "s2bekko"):
                emit("s2", line, "bekko_replay")
    for f in sorted((SRC400 / "sister").glob("*.jsonl.gz")):
        if f.name.split("__")[0] in ("bfcl", "when2call", "contractnli", "finentity", "nli4ct", "ragtruth"):
            for line in lines(f):
                if keep_frac(line, 0.5 * sample, "s2sister"):
                    emit("s2", line, "src400/sister_replay")
    for line in lines(D / "new400" / "gen400.train.jsonl.gz"):
        if keep_frac(line, 0.5 * sample, "s2gen"):
            emit("s2", line, "gen400_replay", copies=1)
    for line in lines(D / "t2_invariance.clean.jsonl.gz"):
        if keep_frac(line, 0.2 * sample, "s2t2"):
            emit("s2", line, "t2_replay")
    for line in lines(D / "mix_v2c.dev.jsonl.gz"):
        if keep_frac(line, 0.5 * sample, "s2dev"):
            s = src_of(line)
            emit("s2", line, "dev", dev=True)
    # ---------------- stage 3
    p3 = Counter()
    for line in lines(D / "mix_v3.train.jsonl.gz"):
        s = src_of(line)
        if drop_extra and s.startswith(drop_extra):
            continue
        if s in PUB_EXCLUDED:
            stats["dropped_rule"]["s3|apibank"] += 1
            continue
        if s.startswith("pub/"):
            p3[s] += 1
            if p3[s] > S3_PUB_CAP:
                stats["dropped_rule"]["s3|pub_cap"] += 1
                continue
        # long rows are what stage 3 is for; shorter replay rows are thinned (8k-length batches are ~6x slower)
        frac = sample if len(line) > LONG_CHARS else S3_SHORT_FRAC * sample
        if keep_frac(line, frac, "s3"):
            emit("s3", line, s.split("/")[0] if not s.startswith("pub/") else s)
    for line in lines(D / "mix_v3.dev.jsonl.gz"):
        if keep_frac(line, sample, "s3dev"):
            s = src_of(line)
            emit("s3", line, "dev", dev=True)

    for s in out.values():
        for f in s.values():
            f.close()
    res = {k: dict(sorted(v.items())) for k, v in stats.items()}
    res["totals"] = {k: sum(v.values()) for k, v in stats.items()}
    res["exact_per_source"] = {"rewritten": dict(n_rewritten), "original_template": dict(taken)}
    res["params"] = {"sample": sample, "bekko_cap": a.bekko_cap, "exact_cap": EXACT_CAP, "s3_pub_cap": S3_PUB_CAP,
                     "long_chars": LONG_CHARS, "bekko_excluded": sorted(bekko_ex), "t3_reserved": len(reserved)}
    json.dump(res, open(D / f"{prefix}.stats.json", "w"), indent=1)
    print(json.dumps(res["totals"], indent=1))


if __name__ == "__main__":
    main()
