# GPU-5: experiments for the IEEE Access resubmission (prepared 2026-11-26; NOT launched)

Pre-registration, decision rules and the input checks are in `../README.md` §20 (written before any run). This file is
the operator's sheet: what runs, in which order, how long, how much, the gates, and the exact commands. Nothing here
has been launched; no instance was started; nothing was pushed or published.

Machine: Lambda **A100 40 GB SXM4** (gpu_1x_a100_sxm4, **US$1.99/h**), as GPU-1/2/3/4. Two sessions:
**A** (blocks 1, 2, 3, 4, 5, 7) and **B** (block 6, the second-size reader study). B can run on the same instance right
after A's `ALL DONE` (setup is idempotent, ~5 min) or on a new one after reading A's J-fresh gate. Two sessions are
recommended: the gate result can change block 6 (`ADD_JFRESH`), a crash or a lost monitor costs less, and A's real
spend sets B's cap.

## 1. Run order and expected time / cost

Basis = measured STATUS times of GPU-1 (3 inference lanes on one A100), GPU-2/3/4 (trainings and evals), the
150M v2 stage-1 log (`runs/c150v2s1.log.jsonl`) and the CPU census of this preparation. Ranges are the low/high
reading of those bases; the first number is the planning value.

### Session A (`run_gpu5.sh`, tmux `gpu5`, STATUS `~/results/gpu5/STATUS`)

| # | Block (reviewer items) | What | Basis | Wall | US$ |
|---|---|---|---|---:|---:|
| 0 | setup | push ~575 MB, venv, ~12 GB of models at pinned revisions; md5; offline load check; **engine smoke test** (every jobs5 engine answers 3 S1 requests on the GPU before any training) | GPU-3: 7 min with 9 models; GPU-1: ~20 min with 17 models | 0:30 (0:20–0:45) | 1.0 (0.7–1.5) |
| 1 | **J-fresh gate** (R1.6, R4.2) | Jfresh s0–s2 on fresh500k, 0.6 cap; eval lane (pub15, btzsc500, s1_60, E4) | Jcomp: 723 s alone, 911 s beside an eval (GPU-3), + ~1.5 min to read 500k rows; joint eval with E4 ≈ 11.7 min | 0:50 (0:42–1:00) | 1.7 (1.4–2.0) |
| 2a | n = 5 (R1.7, R4.3, R5.3) | P s3, s4 and Praw s3, s4, each **alone** (`--grad_ckpt`) | Praw alone 3,399 / 3,409 / 3,461 s (GPU-3/4); P has the same size and tokens | 3:52 (3:45–4:05) | 7.7 (7.5–8.1) |
| 2b | n = 5 | Jcomp s3, s4, JrawComp s3, s4 at the 0.6 cap; eval lane: Jfresh s2, the 4 per-option evals, the joint evals | 911–1,320 s per joint run beside an eval (GPU-3/4); per-option eval beside a training ≈ 22 min (GPU-4) | 1:30 (1:20–1:45) | 3.0 (2.7–3.5) |
| 3–5 | comparators (R1.4, R4.5, R5.2), NLI windows (R1.5, R5.1), LLM (R4.5, R5.1) | `jobs5.tsv` on 3 lanes, longest first, optional jobs last; then sweep + scoring | GPU-1 lane times: Crivo-400M S1+BTZSC 7,655 s, Crivo-150M 3,954 s, Crivo-68M 2,706 s, Crivo-17M 1,395 s; DeBERTa S1 4,241 s × 2.36 (windows), BART S1 ~50 min × 1.58; Gemma letter S1 5,558 s + BTZSC 7,011 s per order. Mandatory jobs sum 17.3 lane-hours | 5:50 (4:30–7:30) | 11.6 (9.0–14.9) |
| 5+ | optional LLM jobs | Gemma chat k=2 on BTZSC full (3.9 lane-h), k=4 on S1-60 (1.8 lane-h) | as above | +1:55 (1:20–2:40) | +3.8 (2.7–5.3) |
| 6 | latency + **throughput** (R4.10) | lat1000 one request at a time for the 11 new systems; 32M joint vs per-option at batch 1/8/32/128, 2 passes; GPU alone | GPU-3 E6: 3 systems × 2 passes in 5 min | 0:35 (0:25–0:50) | 1.2 (0.8–1.7) |
| — | sweeps, scoring, fetch (~3.5 GB), md5 | | GPU-3/4 | 0:15 | 0.5 |
| | **Session A, mandatory** | | | **≈ 13.4 h (11.4–16.1)** | **≈ US$26.7 (22.7–32.0)** |
| | **Session A, with optional LLM jobs** | | | ≈ 15.3 h (12.7–18.8) | ≈ US$30.5 (25.4–37.3) |

The 2b eval lane runs ~45 min past the last joint training; the inference lanes start when the trainings end (two
lanes while the eval lane is alive, three after), so the tail is hidden in block 3–5's time.

### Session B (`run_gpu5b.sh`, tmux `gpu5b`, STATUS `~/results/gpu5b/STATUS`)

| # | Block (R5.3, R1.2) | What | Basis | Wall | US$ |
|---|---|---|---|---:|---:|
| 0 | setup | push ~300 MB (+209 MB fresh500k only with `ADD_JFRESH=1`), 3 models | | 0:12 | 0.4 |
| 1 | **pilot + go/no-go** | P150: 300 steps of the true schedule (`train_reader5.py`); J150: 300 steps (`train_ablate.py --grad_ckpt`, peak memory); eval-rate test of both pilot checkpoints on ~300 spread requests per set; `gate150.py` | — | 0:20 (0:15–0:30) | 0.7 |
| 2 | P150 s0–s2, alone | exact micro-batches, `--grad_ckpt` | 32M P: 0.50 s/step with 5.2 padded tokens per real token; packing brings that to ~1.32 (`po32/padding.json`), offsetting most of the ~8.8× FLOP per token of 150M → 0.35–0.8 s/step | 3:15 (2:00–4:30) | 6.5 (4.0–9.0) |
| 3 | J150 s0–s2, Jcomp150 s0–s2 (0.6 cap) + eval lane (3 per-option, 6 joint with E4); a second eval lane once the trainings end | `train_ablate.py --grad_ckpt` | trainings: 150M joint ≈ 3.9× the 32M rate on a shared A100 (c150v2s1 vs c32v2s1 logs) × 1.3 for checkpointing and the lane → 3.5–6.5 h. **Evals dominate**: at 32M a per-option eval took 0.054 s/request alone (33 min for pub15 + btzsc500 + s1_60) and a joint one 0.010 s/request; × 3–5 at 150M → 1.6–2.7 h per per-option seed and 0.45–0.75 h per joint seed with E4 → one lane = 7.5–12.6 h | 10:00 (7:30–12:40) | 19.9 (14.9–25.2) |
| — | sweeps, compare, fetch | | | 0:15 | 0.5 |
| | **Session B at 150M** | | | **≈ 14.0 h (10.3–17.9)** | **≈ US$27.9 (20.5–35.6)** |
| | Session B at 68M (fallback) | | | ≈ 7.5 h (5.5–10) | ≈ US$15 (11–20) |

`gate150.py` prices the block from the pilot with the same structure (P alone, then the joint trainings beside one eval
lane, the lane's remainder after them, + setup, pilot, fetch, × 1.10 margin); the second lane is not credited (a 150M
eval may already fill the GPU), so the gate is conservative.

### Totals

| | Wall | Cost |
|---|---:|---:|
| A mandatory + B at 150M | ≈ 27.4 h (21.7–34.0) | **≈ US$54.6 (43.2–67.6)** |
| A with optional + B at 150M | ≈ 29.3 h (23.0–36.7) | ≈ US$58.4 (45.9–72.9) |
| worst case allowed by the gates (A high, with optional jobs, + B stopped at its cap) | | ≈ US$37 + 45 = **US$82** |

Under the **US$75 target**: everything, including the optional LLM jobs, at the planning values (US$58) and at the high
end of the ranges (US$73). Under the **US$100 cap**: everything, even if session B runs up to its own cap (US$82).
Set session B's cap from A's real spend: `CAP = min(45, 100 − A_actual − 5)`; if A ends above US$40, run B without the
optional LLM jobs having been run in A (they are the only discretionary item; `touch ~/results/gpu5/inf/STOP_OPTIONAL`).

## 2. Gates (pre-registered in `../README.md` §20.1)

1. **J-fresh gate** (end of block 2b, written to STATUS as `GATE (pre-registered …)`; `compare5.py` section A):
   P − Jfresh on pub15 skill, Welch 95% CI → SURVIVES / CLOSED / INCONCLUSIVE / REVERSED, with the consequences for the
   paper fixed in §20.1. It does not stop session A. If it is not SURVIVES, the author decides whether session B runs
   with `ADD_JFRESH=1` (3 J-fresh runs at the second size, ~+US$5).
2. **Block 6 go/no-go** (start of session B; `gate150.py`): extrapolated block cost > `CAP` (US$45) or P150 infeasible
   (OOM at the smallest micro-batch, exit 2) → 68M with the same pilot; 68M > `CAP` → STOP (nothing else runs).
   **Memory:** the flat per-option batch of `train_ablate.py` (GPU-2's P; 5.2 padded tokens per real token, ~100k real
   tokens per step) does not fit a 150M encoder in 40 GB even with checkpointing (estimated ~35 GB of layer
   checkpoints plus ~30 GB for one layer's recomputation); the 32M P already needed `--grad_ckpt` and still dropped
   batches beside an eval. Hence `train_reader5.py` (same gradient, exact micro-batches of ≤ 49,152 padded tokens).
   With it, P150 needs well under 40 GB (largest micro-batch ≈ 49k tokens through one checkpointed layer), so **no
   larger instance is needed**. Only if the pilot fails at the micro-batch floor would the flat recipe need an
   **A100 80 GB** (Lambda gpu_1x_a100_sxm4_80gb, when available) or an **H100 80 GB** (US$4.29/h in §19's quote):
   block 6 at 150M would then cost ≈ 2.2× on H100 (≈ US$45–65), above the cap, and the rule switches to 68M.
   The joint arms at 150M use `--grad_ckpt`; the pilot records their peak (`memwrap.py`): above 0.6 × 40 GB they run
   uncapped and alone (the gate's cost model accounts for it).
3. **Live budget control** (session A): `touch ~/results/gpu5/inf/STOP_OPTIONAL` stops new optional jobs; already
   running jobs finish. Monitor every 10 minutes; the GPU must never sit idle (memory note: caffeinate from the first
   rsync).

## 3. Commands (do not run before the instance exists; the scripts never create or terminate one)

```bash
# Session A (from the Mac)
caffeinate -dims bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> a
bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> status a        # every 10 min
bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> fetch a         # on ALL DONE -> paper/exp/results_gpu5/ (md5 checked)
# Session B (same box after A, or a new box)
caffeinate -dims bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> b
#   with the J-fresh amendment, if approved:  ssh ubuntu@<ip> 'tmux kill-session -t gpu5b'; then
#   ssh ubuntu@<ip> 'tmux new -d -s gpu5b "ADD_JFRESH=1 CAP=<cap> bash ~/pareto/paper/exp/gpu5/run_gpu5b.sh > ~/results/gpu5b/run.log 2>&1"'
bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> status b
bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> fetch b         # -> paper/exp/results_gpu5b/
# then terminate the instance yourself and check `lambda budget`
```

After the fetch, on the Mac (CPU, one process at a time):

```bash
cd pareto/paper/exp
python3 gpu5/compare5.py --gpu2 results_gpu2 --gpu3 results_gpu3 --gpu4 results_gpu4 --gpu5 results_gpu5 \
    [--gpu5b results_gpu5b] --out results_gpu5/compare5.json > results_gpu5/compare5.txt   # gate, n=5 2x2, second size
python3 -I gpu5/tables5.py --res1 results_gpu --res5 results_gpu5 --out stats/gpu5          # S1 ~3 min, BTZSC ~8 min, <0.5 GB
python3 gpu5/audit_comparators.py                                                            # name-level exposure table
```

Outputs for the paper:
- `results_gpu5/compare5.txt|json`: the J-fresh verdict (section A), the n = 5 2×2 with Welch CIs (B; Table 3 rows and
  the n = 3 originals beside them), the second-size rows P / J-comp / J and their contrasts (C; new rows of the
  reader-study table), training tokens and OOM counts.
- `stats/gpu5/tables5.md|json`, `s1.json`, `btzsc.json`: comparator / windowed-NLI / chat-LLM rows of the S1-Arena and
  BTZSC tables with the paper's item-level paired bootstrap (all / unseen, ECE, Brier, pairs with every Crivo and with
  the system's own original), unanswered questions, the census (read whole / cut / refused; unseen split), latency
  (`results_gpu5/e6/*.gpu.json`, per-request files beside) and batched throughput (`results_gpu5/tp/*.json`).
- `gpu5/audit_comparators.md`: declared training data vs BTZSC / S1-Arena (name level).

## 4. Inputs pushed to the box

| On the box | From the Mac | Size | md5 (`inputs.md5.box`) |
|---|---|---:|---|
| `exp/a1a2/sub150k.jsonl.gz`, `.t400.npz`, `gold_only` | `gpu3/inputs/` | 59.5 + 3.5 MB + 4 KB | e1cea1bd…, e2048e89…, c45fe656… |
| `exp/fresh/fresh500k.jsonl.gz`, `.t400.npz` (A; B only with `ADD_JFRESH`) | `gpu5/inputs/fresh/` (`make_fresh.py`) | 197.2 + 11.7 MB | ab164de2…, c8e98ac1… |
| `evalsets/{pub15,btzsc500,s1_60}.jsonl` | `gpu3/inputs/evalsets/` | 58.2 + 22.7 + 49.2 MB | 2124e969…, e76d0abe…, 7c673515… |
| `e4/req/{orig,perm1,perm2,perm3,rev,yn}.jsonl` | `gpu3/inputs/e4/` | 5 × 9.3 + 0.8 MB | 4643cfec… (orig) … |
| `req/lat1000.jsonl` (A) | `gpu3/inputs/` | 3.4 MB | ff000a1a… |
| `req/s1_all.jsonl`, `req/btzsc_full.jsonl` (A; pushed gzipped, 26.1 + 38.9 MB) | `stats/gpu1/req/` via `gpu5/inputs/req/*.gz` | 167.2 + 427.0 MB | 3159ca24…, 9bbbabf3… (= GPU-1, §17) |
| `s1arena/{data,code}` | `stats/gpu1/ext/` | 41 + 6.6 MB | (S1-Arena snapshot and code of GPU-1) |
| `exp/gpu{2,3,4}_ref/` | score files / configs of `results_gpu{2,3,4}` | < 5 MB | for `compare5.py` on the box |
| code | `train/`, `kit/`, `paper/exp/` (without results, stats, inputs) | ~3 MB | |

Session A pushes ≈ 575 MB, session B ≈ 300 MB. Models are downloaded on the box at pinned revisions
(`setup_gpu5.sh`; Gemma needs `HF_TOKEN`, handed over on stdin by `launch.sh`, never written to the box).

## 5. Files

| File | Role |
|---|---|
| `make_fresh.py` | J-fresh rows: S150 (= sub150k, verified row by row) + 350,000 new rows dropped of any eval-set hit; teacher re-indexed |
| `disjoint.py` | row-level overlap of training rows with pub15 / btzsc500 / s1_60 / E4 (contam.py's matcher, row indices kept) |
| `steps.py` | train_ablate step counts without loading rows (reproduces 6,858 / 6,860 / 6,859 and 2,112) |
| `run_gpu5.sh`, `run_gpu5b.sh`, `setup_gpu5.sh`, `launch.sh` | sessions A and B |
| `jobs5.tsv` | inference jobs (name, set, engine, options, batch, lane-hour estimate, block, priority) |
| `engines5.py` | Bekko, Dinah-1, GLiClass, ModernBERT-Instruct, UniMC, windowed NLI, chat-template LLM engines (+ tokenizer-only `plan`) |
| `count_limits.py` | census of inputs read whole / cut / refused per baseline (tokenizer only) |
| `train_reader5.py` | per-option trainer for 150M / 68M: train_ablate's recipe and steps, exact micro-batches (po32 `run_step`) |
| `memwrap.py` | peak GPU memory of an unchanged training script |
| `gate150.py` | block 6 go/no-go from the pilot |
| `throughput.py` | batched throughput (R4.10) |
| `compare5.py` | J-fresh gate, n = 5 2×2, second-size rows (Welch, `gpu4/compare.py` code) |
| `tables5.py` | S1-Arena / BTZSC rows of the new systems through `stats/paired_bootstrap.py` (unchanged) |
| `comparator_sources.json`, `audit_comparators.py` | declared training data of the comparators and the name-level audit |
| `inputs.md5.box`, `inputs/` | md5 list; built inputs (`fresh/`, `req/` gz); `counts/` = S1 census of the NLI baselines |
| `dry/` | Mac dry runs: `make_standins.py` (tiny random stand-ins with the real tokenizers/code), `test_engines.py`, `check_mb.py`, `make_dry.sh` |

Existing files changed: none (only `../README.md` §20 appended). `a1a2/train_ablate.py`, `a1a2/peropt.py`,
`common/*`, `stats/paired_bootstrap.py`, `po32/train_po.py` are imported unchanged.

## 6. Dry runs on the Mac (CPU, 2026-11-26) and what they do not cover

Environment: a scratch venv (Python 3.11, torch 2.15 CPU, transformers 5.19.0, sentence-transformers 6.1.0, gliclass
0.1.22, pyarrow), one Python process at a time except where stated; peak RSS ≤ 3.9 GB (the all-engine test), ≤ 1.2 GB
otherwise. **No multi-GB weights were downloaded**: the comparators ran as tiny random stand-ins built from each
model's real tokenizer, code and config shape (`dry/make_standins.py`: Dinah-1 with its own `dinah.py` / `experts.py`
and both experts, ModernBERT-Instruct, UniMC/ALBERT, DeBERTa-v3 zs-v2, BART-MNLI, Gemma-3-1B-it, Qwen3-1.7B), except
Bekko-17M (67 MB) and GLiClass-instruct-edge (131 MB), which are small real checkpoints of the same code paths.
Stand-in scores are meaningless; only code paths were tested.

1. **Inputs (real, full size).** `make_fresh.py` built fresh500k (148 s, 1.0 GB RSS): S150 equal to the shipped
   sub150k row by row; candidates and S150 hit the evaluation sets at the same rate (0.746% vs 0.744%); 2,724
   candidates dropped. `steps.py --check` reproduces 6,858 / 6,860 / 6,859 and 2,112, and gives P s3 / s4 = 6,859 /
   6,859 and fresh500k 7,009–7,011 joint batches per epoch (≥ N_s, so no row is read twice).
2. **Engines** (`dry/test_engines.py`, 9 requests incl. a 13.5k-token synthetic one): every engine's answers pass
   `run_requests.validate`; `__call__` = `batch_call` (max |Δp| 0); `plan()` runs from the tokenizer alone; hard limits
   refuse what they must (Dinah-1 and ModernBERT-Instruct > 8,192 tokens; GLiClass, MBI and the LLMs where options do
   not fit); NLI windows: one window = `NLIEngine` exactly (max |Δp| 0); a 2.1k-token premise → 5 windows; chat orders
   = the pre-registered shifts; UniMC mask: attention from option 1 to option 2 exactly 0, text tokens do attend
   option 2, eager = SDPA logits (6e-8), so the additive 4-D mask reaches attention in transformers 5.19.
3. **Census** (`count_limits.py`, real tokenizers, full S1): DeBERTa / BART refused questions 170 / 89 = GPU-1's
   outputs exactly; premise cut in 12,346 / 7,234 of 41,183 requests; window cost 2.36× / 1.58×.
4. **150M trainer** (`dry/check_mb.py`, fp32): step gradient vs the flat batch max |Δ| 2.3e-7 (grad scale 2.9e-4;
   74 micro-batches, 17 two-pass questions); 4 training steps of both trainers → weights within 8.7e-6, same steps,
   questions and tokens.
5. **Tables** (`tables5.py` on S1 with three fake new systems = GPU-1 outputs under new names, 3 min, 0.39 GB): the
   bootstrap reproduces GPU-1's published values exactly (e.g. DeBERTa all 0.416 [0.412, 0.420]; Crivo-68M − DeBERTa
   unseen +0.0265 [+0.0198, +0.0332]) and adds the new-vs-original pairs. The BTZSC half runs the same functions (not
   rerun: ~8 min).
6. **Session A, real code, serial** (`run_gpu5.sh` on a fake box from `dry/make_dry.sh`: 60 / 80 training rows, 4
   requests per eval set and E4 file, 5–6 per inference set; `JSTEPS` 3; tiny Ettin stand-in as both bases):
   md5 + offline prefetch → GPU smoke of every engine (real Bekko-17M P(terrible) 0.968, GLiClass-edge 0.753) →
   Jfresh s0–s2 → P / Praw s3, s4 → Jcomp / JrawComp s3, s4 → all 11 evals with 0 effective errors → compare5 gate
   line → 9 inference jobs + scoring (BTZSC and S1 adapters) → latency (6 systems) and throughput (both readers) →
   `ALL DONE`. A first pass also ran the CPU census lane beside it (all counts written).
7. **Session A, control flow in parallel** (`dry/stub_py.sh` replaces python for trainings, requests and scorers; the
   md5 / prefetch / smoke / compare code is real): 3 inference lanes with the eval lane alive; `STUB_SKIPS` on
   Jfresh s1 (retrained alone before the per-option block) and Jcomp s4 (retrained alone after the inference, then
   evaluated, compare rerun); an injected eval error swept and fixed; `STOP_OPTIONAL` skipped both optional jobs;
   mandatory jobs started longest first.
8. **Session B, real code**: (B1) pilot at 150M (train_reader5 `--stop_after`, memwrap + train_ablate `--grad_ckpt`,
   eval-rate tests) → gate → SWITCH68 → pilot at 68M → STOP (3-step pilots give no step time: the expected path);
   (B2) `FORCE_SIZE=150`: P150 via train_reader5 (micro-batches, pad ratio 1.84 on tiny data), J150 / Jcomp150 via
   train_ablate, evals with 0 effective errors, sweeps, `compare5.py --gpu5b` section C. (B3) stub control flow in
   parallel: pilot → GO150 → P150 s0–s2 alone → J150 / Jcomp150 at the cap with one eval lane → a second lane once
   the trainings end (the two split the evals through claims) → a `STUB_SKIPS` seed retrained alone, uncapped, and
   re-evaluated → sweeps → compare. `gate150.py` on synthetic pilots: GO68 / SWITCH68 / infeasible-P / joint-alone.

**Found and fixed during the dry runs:** NLI windows refused 543 requests whose hypothesis left < 128 premise
tokens (now only a hypothesis that alone fills the context is refused, as `NLIEngine`); training tokens of the
micro-batched trainer counted the two-pass recomputation (now counted once, equal to train_ablate's); UniMC's
"options halved" flag never set; the disjointness targets first used the longest state leaf, which for pub15 is often a
template shared by many requests (now: item-specific leaves only); session B could leave a retrained seed unevaluated
behind a stale eval claim, its eval-rate test counted model loading (now the per-request compute time that
run_requests records) and called the interpreter directly instead of `$PY`; the gate's "half the gap" rule was undefined
when P − J-comp ≤ 0 (verdict NO_GAP added before any run); compare5 required metadata in every config.

**Not covered on the Mac (box only):** real GPU throughput and memory (above all P150 at 49,152 micro tokens and the
150M joint arms at the 0.6 cap; the pilot measures both before anything is committed); bf16 / SDPA kernels of every
comparator at real size (the GPU smoke test in phase 0 runs each one before any training, so a failure is seen ~6 h
before its job starts); Bekko's remote code with the CUDA build (tested only with the 17M on CPU, transformers 5.19 and
torch 2.15 instead of its pinned 5.17 / 2.10); Dinah-1's real weights and calibration file (stand-in config); Gemma's
gated download (needs `HF_TOKEN`); `setup_gpu5.sh` and `launch.sh` themselves; the BTZSC half of `tables5.py` on real
outputs; the CPU census of the comparators on the full request files (it runs on the box CPU during the trainings).

## 7. Risks and fairness notes

- **Bekko has no licence** on its card ("remains to be finalized"). Running public weights for evaluation is common
  practice, but the paper should say so; no weights are redistributed. It truncates long queries natively (balanced
  truncation at 7,997 tokens); the census counts how many inputs it reads cut. It is a per-candidate reader over a
  shared prefix, i.e. a per-option reader: relevant to the paper's thesis.
- **Dinah-1's code expert runs Python** taken from benchmark items (its sandbox: `python -I -S`, 2 s CPU, 1 GB, no
  files). Acceptable on a disposable GPU box; it is the released system's behaviour (the board's Dinah-1 row uses it).
  Its calculator expert is slow (~0.6 s per numeric item); the number of such items in S1 / BTZSC is unknown, so its
  lane time is the least certain of the comparators.
- **Native limits penalize some comparators on many-label sets**, by design of their own interface:
  ModernBERT-Instruct reads at most 52 single-token letters (BTZSC banking77 has 77 labels, S1 has 66- and 235-option
  tasks); GLiClass must fit every label in 1,024 tokens; UniMC halves option texts until they fit in 480 of 512 tokens
  and refuses the rest. All are counted and reported as refused (the paper's rule: unanswered = wrong), with the
  census separating "cannot read the options" from "cuts the text". A reviewer could ask for a split-and-merge
  protocol for these models; it is not their native way and is not pre-registered.
- **Training-data exposure of the comparators** is only partly knowable: Bekko and Dinah-1 publish source lists
  (Bekko: 3 BTZSC datasets and 28 S1 tasks named; Dinah-1: 2 and 17), GLiClass only its fine-tuning sets, and
  ModernBERT-Instruct (FLAN) and UniMC are reported UNKNOWN. A row-level audit is possible for Bekko only (public
  dataset, 3.9 GB: `PYTHONHASHSEED=0 python common/contam.py --targets <S1 or BTZSC targets> --train <bekko parquet
  converted to rows> --workers 15` on a CPU VM; not run).
- **Gemma-3-1B-it is gated**: without `HF_TOKEN` its prefetch fails (the smoke test flags it). Fallback, decided now:
  `Qwen/Qwen3-1.7B` @ 70d244cc (Apache-2.0, not gated; 1.7B, above the ≤ 1.5B target, ~2× Gemma's cost), by editing
  the three `chat-gemma-*` lines of `~/pareto/paper/exp/gpu5/jobs5.tsv` on the box (model= and revision=) and
  prefetching it in a second shell (`~/venv/bin/python -c "from huggingface_hub import snapshot_download as s;
  s('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')"`) while the trainings run: the inference
  phase reads the job list only when it starts. The protocol is unchanged.
- **Cost uncertainty** is largest for the LLM jobs (GPU-1's letter runs give 3.1 lane-h for S1 with 2 orders) and for
  the 150M evals (the gate measures them first). The optional LLM jobs run last and can be stopped live.
- **Box effect**: the 2×2 cells now pool four boxes (GPU-2/3/4/5); same code, inputs (md5) and flags; named as a caveat.
- **P s3 / s4 OOM skips**: P s0 / s2 dropped 2 / 6 batches in GPU-2 because evals shared the GPU; here they train
  alone (as GPU-3/4's Praw, 0 skips). Any skip is reported, as before.
