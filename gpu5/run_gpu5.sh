#!/bin/bash
# GPU-5 session A (README §20; gpu5/README.md): one A100 40 GB. Resumable: re-run after a crash, every finished output
# is skipped. STATUS: ~/results/gpu5/STATUS. Phases:
#   0  inputs md5 + offline prefetch check; a CPU lane starts (count_limits.py census of every baseline, nice 10)
#   1  [block 1] Jfresh s0, s1, s2: joint reader, J's flags, on fresh500k (sub150k + 350,000 distinct new rows),
#      --epochs 1 --max_steps N_s (P's step count) -> every row read at most once. CUDA_MEMFRAC 0.6, serial. ONE eval
#      lane beside them (Jfresh s0 beside s1, s1 beside s2; each waits for its checkpoint).
#   2  [block 2] P s3, P s4, Praw s3, Praw s4: per-option reader (reranker / raw init), GPU-2 P's flags (--grad_ckpt,
#      uncapped, 1 epoch), each ALONE (the script refuses to start one beside any job).
#   3  [block 2] Jcomp s3, s4 then JrawComp s3, s4 (joint, --epochs 4 --max_steps 6859 = P s3/s4's step count), 0.6 cap,
#      serial, with the eval lane: Jfresh s2, P s3, P s4, Praw s3, Praw s4, Jcomp s3, Jcomp s4, JrawComp s3; then JrawComp
#      s4 after the last training. A capped seed that drops a batch is retrained alone, uncapped (as GPU-3/4).
#   4  sweeps (GPU free of training), scoring, compare5.py -> the J-fresh GATE line in STATUS
#   5  [blocks 3-5] inference: jobs5.tsv on INF_LANES (3) worker lanes pulling the longest job first; then a sweep of
#      effective errors (one request per call, GPU free) and scoring (BTZSC macro-F1, S1-Arena metrics)
#   6  [blocks 5, 7] GPU alone: E6-style latency (lat1000, one request at a time) of the new systems; batched throughput of
#      the 32M joint (released v2) and per-option (P_s0 = released per-option seed 0) readers
# Evals: pub15, btzsc500, s1_60 (+ E4 for the joint arms Jfresh and Jcomp, as GPU-3). Joint = crivo engine, code= crivo-32m
# c14221dd, --batch 64; per-option = PerOptionEngine.batch_call, --batch 32 (as GPU-2/3/4).
set -uo pipefail
MAIN=$$
BOX=${BOX:-$HOME}; E=${E:-$BOX/pareto/paper/exp}; A=$E/a1a2; G5=$E/gpu5; TR=${TR:-$BOX/pareto/train}
D=${D:-$HOME/exp/a1a2}; F=${F:-$HOME/exp/fresh}; O=${O:-$HOME/results/gpu5}; PY=${PY:-$HOME/venv/bin/python}
EV=${EV:-$HOME/evalsets}; E4=${E4:-$HOME/e4/req}; Q=${Q:-$HOME/req}; S1D=${S1D:-$HOME/s1arena/data}; S1C=${S1C:-$HOME/s1arena/code}
GPU2=${GPU2:-$HOME/exp/gpu2_ref}; GPU3=${GPU3:-$HOME/exp/gpu3_ref}; GPU4=${GPU4:-$HOME/exp/gpu4_ref}
JMEM=${JMEM:-0.6}; FSEEDS=${FSEEDS:-0 1 2}; NSEEDS=${NSEEDS:-3 4}
JSTEPS=${JSTEPS:-"0:6858 1:6860 2:6859 3:6859 4:6859"}   # P's total per seed (GPU-2 logs; s3/s4 from gpu5/steps.py)
EXTRA_TRAIN=${EXTRA_TRAIN:-}; SERIAL_EVAL=${SERIAL_EVAL:-0}; INF_LANES=${INF_LANES:-3}; JOBS=${JOBS:-$G5/jobs5.tsv}
INF_SKIP_OPTIONAL=${INF_SKIP_OPTIONAL:-0}   # 1: skip the optional (priority 1) jobs; or touch ~/results/gpu5/inf/STOP_OPTIONAL live
SKIP_CPU_LANE=${SKIP_CPU_LANE:-0}; SKIP_INF=${SKIP_INF:-0}; SKIP_E6=${SKIP_E6:-0}; LAT_N=${LAT_N:-1000}; INF_LIMIT=${INF_LIMIT:-0}
RERANK=${RERANK:-cross-encoder/ettin-reranker-32m-v1}; RAW=${RAW:-jhu-clsp/ettin-encoder-32m}   # overrides: dry runs only
REV32=c14221dd5cb4953fa83dc40ccf3b90b37126668e
mkdir -p $O/ck $O/ev $O/logs $O/inf/claims $O/e6 $O/tp $O/counts
export HF_HUB_OFFLINE=1 PYTHONPATH=${KIT:-$BOX/pareto/kit}:$A:$G5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
ST=$O/STATUS
st(){ echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }
die(){ st "FAILED $*"; exit 1; }
snap(){ ls -d $HOME/.cache/huggingface/hub/models--${1//\//--}/snapshots/${2:-*} 2>/dev/null | head -1; }
CODE=${CODE:-$(snap tardellirs/crivo-32m ${REV32:0:8}*)}
[ -f $CODE/crivo.py ] && [ -f $CODE/model.safetensors ] || die "crivo-32m snapshot $REV32 missing (CODE=$CODE)"
PS0=${PS0:-$(snap tardellirs/crivo-32m-per-option-ablation)/seed0}
G=$(cat $D/gold_only)
BASEF="--lr 1e-4 --head_lr 5e-4 --warmup 0.05 --max_len 2048 --max_tokens 24576 --max_items 128 --workers 6 --skip_oom"
SUB="--train $D/sub150k.jsonl.gz --teacher $D/sub150k.t400.npz"
FRESH="--train $F/fresh500k.jsonl.gz --teacher $F/fresh500k.t400.npz"
E4ARMS=" Jfresh Jcomp "     # joint arms evaluated on E4 (flips), as GPU-3's Jcomp

# ---------------- 0. inputs, prefetch, CPU lane
if [ ! -f $O/PREFETCH_OK ]; then
  $PY - "$BOX" ${MD5LIST:-$G5/inputs.md5.box} > $O/logs/md5.log 2>&1 <<'EOF' || die "input md5 mismatch (logs/md5.log)"
import hashlib, sys, os
bad = 0
for line in open(sys.argv[2]):
    h, f = line.split(None, 1); f = os.path.join(sys.argv[1], f.strip())
    m = hashlib.md5()
    if os.path.exists(f):
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                m.update(b)
    got = m.hexdigest() if os.path.exists(f) else "missing"
    print(got == h and "ok" or "BAD", f, got); bad += got != h
sys.exit(1 if bad else 0)
EOF
  $PY - > $O/logs/prefetch.log 2>&1 <<EOF || die "prefetch check (logs/prefetch.log)"
import sys, glob, os; sys.path.insert(0, "$TR")
from model import build
for b in ("$RERANK", "$RAW"):
    m, t = build(b); print("ok", b, sum(p.numel() for p in m.parameters()))
hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
for line in open("$JOBS"):
    if line.startswith("#") or not line.strip():
        continue
    opts = dict(kv.split("=", 1) for kv in line.split("\t")[3].split() if "=" in kv)
    r = opts.get("model")
    if os.path.isdir(r):    # dry runs: a local stand-in folder
        w = glob.glob(f"{r}/**/*.safetensors", recursive=True)
        assert w, "no weights in " + r; print("ok", r, len(w)); continue
    w = glob.glob(f"{hub}/models--{r.replace('/', '--')}/snapshots/*/**/*.safetensors", recursive=True) + \
        glob.glob(f"{hub}/models--{r.replace('/', '--')}/snapshots/*/**/*.bin", recursive=True)
    assert w, "no weights for " + r
    print("ok", r, len(w))
assert os.path.exists("$PS0/model.safetensors"), "per-option seed0 missing"
print("ok P_s0", "$PS0")
EOF
  touch $O/PREFETCH_OK; st "inputs md5 ok; prefetch ok ($(grep -c '^ok' $O/logs/prefetch.log) checks); code=$(basename $CODE); GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
fi
# ---------------- 0b. engine smoke test on the GPU (before any training: a broken comparator is found while trainings run)
if [ "${SKIP_SMOKE:-0}" != 1 ] && [ ! -f $O/SMOKE_DONE ]; then
  mkdir -p $O/smoke
  $PY - $Q/s1_all.jsonl $O/smoke/req.jsonl <<'EOF'
import json, sys
out = open(sys.argv[2], "w")
with open(sys.argv[1]) as f:
    for i, l in enumerate(f):
        if i >= 3:
            break
        out.write(l)
# UniMC's model-card example, as a sanity item for every engine (all should prefer "terrible")
out.write(json.dumps({"id": "smoke/sentiment", "state": "it 's just incredibly dull .", "questions": {"answer": {"type": "choice",
          "instructions": "What is sentiment of follow review?", "criteria": {"great": "it's great", "terrible": "it's terrible"}}}}) + "\n")
EOF
  grep -v '^#' $JOBS | awk -F'\t' 'NF>=7 && !seen[$1]++' | while IFS=$'\t' read -r name set eng opts bt est blk prio; do
    o=(); for kv in $opts; do [ "$kv" = - ] || o+=(--opt "$kv"); done
    $PY $E/common/run_requests.py --engine $eng "${o[@]}" --requests $O/smoke/req.jsonl --out $O/smoke/$name.jsonl --batch 4 >> $O/logs/smoke.log 2>&1
    r=$($PY - $O/smoke/$name.jsonl <<'EOF'
import json, sys, collections
last = {}
try:
    for l in open(sys.argv[1]):
        x = json.loads(l); last[x["id"]] = x
except FileNotFoundError:
    pass
c = collections.Counter(x["status"] for x in last.values())
s = last.get("smoke/sentiment", {})
p = s.get("response", {}).get("answers", {}).get("answer", {}).get("probabilities", {}).get("terrible")
print(dict(c), "P(terrible)=%s" % (None if p is None else round(p, 3)), "" if c.get("error", 0) == 0 and len(last) == 4 else "SMOKE FAIL")
EOF
)
    st "smoke $name: $r"
  done
  touch $O/SMOKE_DONE
fi
cpu_lane(){ # tokenizer-only census of every baseline (inputs read whole / cut / refused), on the box CPU, low priority
  local name set eng opts bt est blk o req
  grep -v '^#' $JOBS | while IFS=$'\t' read -r name set eng opts bt est blk prio; do
    [ -n "$name" ] || continue
    [ "$set" = s1_60 ] && continue
    [ -s $O/counts/${set}_$name.json ] && continue
    o=(); for kv in $opts; do [ "$kv" = - ] || o+=(--opt "$kv"); done
    req=$Q/s1_all.jsonl; [ "$set" = btzsc ] && req=$Q/btzsc_full.jsonl
    CUDA_VISIBLE_DEVICES= nice -n 10 $PY $G5/count_limits.py --engine $eng "${o[@]}" --requests $req --out $O/counts/${set}_$name.json \
      --contam $E/audit_r1/s1arena_contamination.json ${INF_LIMIT:+--limit $INF_LIMIT} > $O/logs/count_${set}_$name.log 2>&1 || echo "count failed $set $name" >> $O/logs/cpu_lane.err
  done
  for m in "MoritzLaurer/deberta-v3-large-zeroshot-v2.0 512 deberta" "facebook/bart-large-mnli 1024 bart"; do set -- $m
    [ -s $O/counts/s1_nliwin_$3.json ] || CUDA_VISIBLE_DEVICES= nice -n 10 $PY $G5/count_limits.py --engine engines5:NLIWindowEngine --opt model=$1 --opt max_length=$2 \
      --requests $Q/s1_all.jsonl --out $O/counts/s1_nliwin_$3.json --contam $E/audit_r1/s1arena_contamination.json ${INF_LIMIT:+--limit $INF_LIMIT} > /dev/null 2>&1
  done
  touch $O/counts/CPU_LANE_DONE
}
[ "$SKIP_CPU_LANE" = 1 ] || [ -f $O/counts/CPU_LANE_DONE ] || { ( cpu_lane ) & }

steps_of(){ for x in $JSTEPS; do [ "${x%%:*}" = "$1" ] && echo ${x#*:}; done; }
busy(){ pgrep -f 'run_requests.py|train_ablate.py' > /dev/null; }
is_po(){ [ "$1" = P ] || [ "$1" = Praw ]; }
train(){ # train <arm> <seed> <memfrac|-> args...   (TRAINED marker when finished and checked for OOM skips)
  local arm=$1 s=$2 mf=$3; shift 3; local out=$O/ck/${arm}_s$s log=$O/logs/${arm}_s$s.train.log
  [ -f $out/model.safetensors ] && { touch $out/TRAINED; return 0; }
  echo "$arm $s" > $O/TRAINING; st "train start $arm s$s"; local t=$(date +%s)
  if [ "$mf" = - ]; then $PY $A/train_ablate.py "$@" --seed $s --out $out $EXTRA_TRAIN > $log 2>&1
  else CUDA_MEMFRAC=$mf $PY $A/train_ablate.py "$@" --seed $s --out $out $EXTRA_TRAIN > $log 2>&1; fi
  local rc=$?; rm -f $O/TRAINING
  [ $rc = 0 ] && [ -f $out/model.safetensors ] || { st "FAIL train $arm s$s (exit $rc)"; return 1; }
  st "train done $arm s$s $(( $(date +%s) - t ))s $(grep -o '"saved".*' $log | sed 's/.*"steps"/"steps"/' | cut -c1-160)"
  grep -q '"saved".*"oom_skips": [1-9]' $log && { st "SKIPS $arm s$s (batches dropped by OOM)"; touch $out/SKIPS; }
  touch $out/TRAINED; return 0
}
run_set(){ local eng=$1 ev=$2 name=$3 req=$4; shift 4
  $PY $E/common/run_requests.py --engine $eng "$@" --requests $req --out $ev/$name.jsonl >> $ev/eval.log 2>&1; }
eval_ck(){ # eval_ck <arm> <seed>
  local arm=$1 s=$2 ck=$O/ck/${1}_s$2 ev=$O/ev/${1}_s$2 eng=crivo o set v
  { [ -f $ev/DONE ] || [ -f $ev/RAN ]; } && return 0
  if is_po $arm; then eng=peropt:PerOptionEngine; o=(--opt path=$ck --batch 32); else o=(--opt path=$ck --opt code=$CODE --batch 64); fi
  mkdir -p $ev/e4; st "eval start $arm s$s"
  for set in pub15 btzsc500 s1_60; do run_set $eng $ev $set $EV/$set.jsonl "${o[@]}"; done
  [[ "$E4ARMS" == *" $arm "* ]] && for v in orig perm1 perm2 perm3 rev yn; do run_set $eng $ev e4/$v $E4/$v.jsonl "${o[@]}"; done
  touch $ev/RAN; st "eval ran $arm s$s"
}
score_ck(){ local arm=$1 ev=$O/ev/${1}_s$2
  $PY $A/score_pub.py --requests $EV/pub15.jsonl --results $ev/pub15.jsonl --out $ev/pub15.score.json > /dev/null 2>>$ev/eval.log
  $PY $E/btzsc/adapter.py score --requests $EV/btzsc500.jsonl --results $ev/btzsc500.jsonl --out $ev/btzsc500.score.json > /dev/null 2>>$ev/eval.log
  $PY $E/s1arena/adapter.py score --data $S1D --code $S1C --requests $EV/s1_60.jsonl --results $ev/s1_60.jsonl --out $ev/s1_60.score.json > /dev/null 2>>$ev/eval.log
  if [[ "$E4ARMS" == *" $arm "* ]]; then $PY $E/e4/perturb.py flips --rows $E4/orig.jsonl --results $ev/e4 > /dev/null 2>>$ev/eval.log; [ -s $ev/e4/flips.json ] || return 1; fi
  [ -s $ev/pub15.score.json ] && [ -s $ev/btzsc500.score.json ] && [ -s $ev/s1_60.score.json ]
}
errs(){ $PY $E/gpu4/eff_errors.py "$@"; }
sweep_ck(){ local arm=$1 s=$2 ck=$O/ck/${1}_s$2 ev=$O/ev/${1}_s$2 eng=crivo o n pair pairs
  [ -f $ev/DONE ] && return 0
  if is_po $arm; then eng=peropt:PerOptionEngine; o=(--opt path=$ck --opt batch_size=8); else o=(--opt path=$ck --opt code=$CODE --opt batch_size=8); fi
  pairs="pub15:$EV/pub15.jsonl btzsc500:$EV/btzsc500.jsonl s1_60:$EV/s1_60.jsonl"
  [[ "$E4ARMS" == *" $arm "* ]] && for v in orig perm1 perm2 perm3 rev yn; do pairs="$pairs e4/$v:$E4/$v.jsonl"; done
  for pair in $pairs; do
    n=$(errs $ev/${pair%%:*}.jsonl ${pair#*:})
    if [ "$n" != 0 ]; then st "sweep $arm s$s ${pair%%:*}: $n effective errors -> batch 1"; run_set $eng $ev ${pair%%:*} ${pair#*:} "${o[@]}"; fi
    n=$(errs $ev/${pair%%:*}.jsonl ${pair#*:}); [ "$n" = 0 ] || { st "FAIL $arm s$s ${pair%%:*}: $n effective errors after sweep"; return 1; }
  done
  score_ck $arm $s || { st "FAIL scoring $arm s$s"; return 1; }
  touch $ev/DONE; st "eval done $arm s$s (0 effective errors)"
}
waitck(){ while [ ! -f $O/ck/${1}_s$2/TRAINED ]; do kill -0 $MAIN 2>/dev/null || return 1; sleep 15; done; }
retrain_skipped(){ # retrain_skipped <arm> <base> <data flags> <extra>: a capped joint seed that dropped batches -> alone, uncapped
  local arm=$1 base=$2 data=$3 extra=$4 s
  for s in $5; do
    [ -f $O/ck/${arm}_s$s/SKIPS ] || continue
    busy && die "a job is running before the $arm s$s retrain (it must run alone)"
    st "retrain $arm s$s alone (uncapped): the capped run dropped batches"
    rm -rf $O/ck/${arm}_s$s.skipped $O/ev/${arm}_s$s.skipped; mv $O/ck/${arm}_s$s $O/ck/${arm}_s$s.skipped
    [ -d $O/ev/${arm}_s$s ] && mv $O/ev/${arm}_s$s $O/ev/${arm}_s$s.skipped
    mv $O/logs/${arm}_s$s.train.log $O/logs/${arm}_s$s.skipped.train.log
    train $arm $s - --reader joint --base $base $data $BASEF --kd_gold_only "$G" $extra --max_steps $(steps_of $s) || die "retrain $arm s$s"
    [ -f $O/ck/${arm}_s$s/SKIPS ] && { st "SKIPS persist for $arm s$s alone: report them"; mv $O/ck/${arm}_s$s/SKIPS $O/ck/${arm}_s$s/SKIPS_ALONE; }
    eval_ck $arm $s
  done
}

# ---------------- 1. J-fresh (block 1)
FL=$(echo $FSEEDS | awk '{print $NF}')
if [ ! -f $O/FRESH_DONE ]; then
  LP=""
  lane1(){ local s; for s in $FSEEDS; do [ "$s" = "$FL" ] && break; waitck Jfresh $s || return 1; [ -f $O/ck/Jfresh_s$s/SKIPS ] || eval_ck Jfresh $s; done; }
  if [ "$SERIAL_EVAL" != 1 ]; then busy && die "a job is running before the J-fresh block"; ( lane1 ) & LP=$!; fi
  for s in $FSEEDS; do
    n=$(steps_of $s); [ -n "$n" ] || die "no step count for seed $s"
    train Jfresh $s $JMEM --reader joint --base $RERANK $FRESH $BASEF --kd_gold_only "$G" --epochs 1 --max_steps $n || die "train Jfresh s$s"
  done
  if [ "$SERIAL_EVAL" = 1 ]; then lane1 || die "eval lane 1"; else [ -n "$LP" ] && { wait $LP || die "eval lane 1"; }; fi
  retrain_skipped Jfresh $RERANK "$FRESH" "--epochs 1" "$FSEEDS"
  touch $O/FRESH_DONE
fi
# ---------------- 2. per-option seeds s3, s4 (block 2), each alone
for arm in P Praw; do
  base=$RERANK; [ $arm = Praw ] && base=$RAW
  for s in $NSEEDS; do
    [ -f $O/ck/${arm}_s$s/model.safetensors ] && continue
    busy && die "another training or eval is running before $arm s$s (it must train alone)"
    train $arm $s - --reader peropt --base $base $SUB $BASEF --kd_gold_only "$G" --epochs 1 --grad_ckpt || die "train $arm s$s"
  done
done
# ---------------- 3. joint seeds s3, s4 (block 2) with the eval lane
NL=$(echo $NSEEDS | awk '{print $NF}')
lane3(){ # one eval at a time: Jfresh s2, P/Praw s3-s4, then each joint checkpoint as it appears (JrawComp s4 last)
  local s
  [ -f $O/ck/Jfresh_s$FL/SKIPS ] || eval_ck Jfresh $FL
  for s in $NSEEDS; do eval_ck P $s; done; for s in $NSEEDS; do eval_ck Praw $s; done
  for s in $NSEEDS; do waitck Jcomp $s || return 1; [ -f $O/ck/Jcomp_s$s/SKIPS ] || eval_ck Jcomp $s; done
  for s in $NSEEDS; do waitck JrawComp $s || return 1; [ -f $O/ck/JrawComp_s$s/SKIPS ] || eval_ck JrawComp $s; done
  touch $O/LANE3_DONE
}
LANE_STARTED=0
if [ ! -f $O/JOINT_TRAINED ]; then
  if [ "$SERIAL_EVAL" != 1 ]; then busy && die "a job is running before the joint block"; ( lane3 ) & LANE_STARTED=1; fi
  for arm in Jcomp JrawComp; do
    base=$RERANK; [ $arm = JrawComp ] && base=$RAW
    for s in $NSEEDS; do
      train $arm $s $JMEM --reader joint --base $base $SUB $BASEF --kd_gold_only "$G" --epochs 4 --max_steps $(steps_of $s) || die "train $arm s$s"
    done
  done
  touch $O/JOINT_TRAINED; st "joint trainings done; the eval lane goes on beside the inference lanes"
fi
if [ ! -f $O/LANE3_DONE ]; then
  if [ "$SERIAL_EVAL" = 1 ]; then lane3 || die "eval lane 3"
  elif [ "$LANE_STARTED" = 0 ]; then ( lane3 ) & fi      # resume after a crash
fi
# ---------------- 4. sweeps, scores, the J-fresh gate (as soon as the eval lane ends; inference may be running)
post_lane(){
  [ -f $O/TRAIN_EVAL_DONE ] && return 0
  while [ ! -f $O/LANE3_DONE ]; do kill -0 $MAIN 2>/dev/null || return 1; sleep 20; done
  local s arm
  for s in $FSEEDS; do [ -f $O/ck/Jfresh_s$s/SKIPS ] || sweep_ck Jfresh $s || return 1; done
  for arm in P Praw Jcomp JrawComp; do for s in $NSEEDS; do [ -f $O/ck/${arm}_s$s/SKIPS ] || sweep_ck $arm $s || return 1; done; done
  $PY $G5/compare5.py --gpu2 $GPU2 --gpu3 $GPU3 --gpu4 $GPU4 --gpu5 $O --out $O/compare5.json > $O/compare5.txt 2>&1 \
    && st "GATE (pre-registered, README §20): $(grep -m1 HEADLINE $O/compare5.txt) | $(grep -m1 'pub15_skill' $O/compare5.txt | cut -c1-140)" \
    || st "compare5.py failed (run it on the Mac after fetch)"
  touch $O/TRAIN_EVAL_DONE; st "TRAIN+EVAL DONE (blocks 1-2)"
}
# ---------------- 5. inference lanes (blocks 3-5)
reqfile(){ case $1 in s1) echo $Q/s1_all.jsonl;; btzsc) echo $Q/btzsc_full.jsonl;; s1_60) echo $EV/s1_60.jsonl;; esac; }
jobs_sorted(){ grep -v '^#' $JOBS | awk -F'\t' 'NF>=7 {if (NF<8) $8=0; print}' OFS='\t' | sort -t$'\t' -k8,8n -k6,6gr; }
inf_job(){ # inf_job <name> <set> <engine> <opts> <batch>
  local name=$1 set=$2 eng=$3 opts=$4 bt=$5 o=() out=$O/inf/$2/$1
  for kv in $opts; do [ "$kv" = - ] || o+=(--opt "$kv"); done
  mkdir -p $O/inf/$set
  $PY $E/common/run_requests.py --engine $eng "${o[@]}" --requests $(reqfile $set) --out $out.jsonl --batch $bt \
    ${INF_LIMIT:+--limit $INF_LIMIT} >> $O/logs/inf_${set}_$name.log 2>&1
}
inf_worker(){ # mandatory jobs first (longest first), then optional ones; a job is claimed with mkdir (atomic)
  local w=$1 name set eng opts bt est blk prio t
  while IFS=$'\t' read -r name set eng opts bt est blk prio; do
    [ -f $O/inf/$set/$name.done ] && continue
    if [ "$prio" = 1 ] && { [ "$INF_SKIP_OPTIONAL" = 1 ] || [ -f $O/inf/STOP_OPTIONAL ]; }; then continue; fi
    mkdir $O/inf/claims/${set}_$name 2>/dev/null || continue
    st "inf start [$w] $set/$name"; t=$(date +%s)
    inf_job "$name" "$set" "$eng" "$opts" "$bt" || st "FAIL inf $set/$name (exit $?)"
    touch $O/inf/$set/$name.done; st "inf done [$w] $set/$name $(( $(date +%s) - t ))s"
  done < <(jobs_sorted)
}
inf_score(){ local name=$1 set=$2 f=$O/inf/$2/$1.jsonl s
  s=${f%.jsonl}.score.json
  case $set in
    btzsc) $PY $E/btzsc/adapter.py score --requests $Q/btzsc_full.jsonl --results $f --out $s > /dev/null 2>>$O/logs/inf_score.log;;
    s1) $PY $E/s1arena/adapter.py score --data $S1D --code $S1C --requests $Q/s1_all.jsonl --results $f --out $s > /dev/null 2>>$O/logs/inf_score.log;;
    s1_60) $PY $E/s1arena/adapter.py score --data $S1D --code $S1C --requests $EV/s1_60.jsonl --results $f --out $s > /dev/null 2>>$O/logs/inf_score.log;;
  esac
  [ -s $s ]
}
if [ "$SKIP_INF" != 1 ] && [ ! -f $O/INF_DONE ]; then
  pgrep -f 'train_ablate.py' > /dev/null && die "a training is still running before the inference lanes"
  rm -rf $O/inf/claims; mkdir -p $O/inf/claims
  if [ "$SERIAL_EVAL" = 1 ]; then post_lane || die "blocks 1-2 evals"; st "inference lanes start (serial)"; inf_worker w0
  else
    st "inference lanes start ($INF_LANES; the last one after the eval lane and the gate)"
    pids=(); for w in $(seq 1 $(( INF_LANES - 1 ))); do ( inf_worker w$w ) & pids+=($!); done
    ( post_lane || st "FAIL blocks 1-2 evals (see STATUS above)"; inf_worker w$INF_LANES ) & pids+=($!)
    for p in "${pids[@]}"; do wait $p; done
  fi
  [ -f $O/TRAIN_EVAL_DONE ] || post_lane || die "blocks 1-2 evals"
  # sweep: effective errors one request per call with the GPU free, then score
  while IFS=$'\t' read -r name set eng opts bt est blk prio; do
    [ -f $O/inf/$set/$name.done ] || continue        # optional job skipped
    n=$(errs $O/inf/$set/$name.jsonl $(reqfile $set))
    [ -n "$INF_LIMIT" ] && [ "$INF_LIMIT" != 0 ] && n=$(( n - $(wc -l < $(reqfile $set)) + INF_LIMIT ))
    if [ "$n" -gt 0 ]; then st "inf sweep $set/$name: $n effective errors -> one request per call"; inf_job "$name" "$set" "$eng" "$opts" 0; fi
    inf_score $name $set && st "inf scored $set/$name" || st "FAIL inf score $set/$name"
  done < <(jobs_sorted)
  touch $O/INF_DONE; st "INFERENCE DONE (blocks 3-5)"
fi
# ---------------- 5b. joint seeds that dropped batches at the cap: retrained alone now (GPU free), then evaluated
if ls $O/ck/*/SKIPS > /dev/null 2>&1; then
  retrain_skipped Jfresh $RERANK "$FRESH" "--epochs 1" "$FSEEDS"
  retrain_skipped Jcomp $RERANK "$SUB" "--epochs 4" "$NSEEDS"
  retrain_skipped JrawComp $RAW "$SUB" "--epochs 4" "$NSEEDS"
  for s in $FSEEDS; do sweep_ck Jfresh $s || die "Jfresh s$s eval"; done
  for arm in Jcomp JrawComp; do for s in $NSEEDS; do sweep_ck $arm $s || die "$arm s$s eval"; done; done
  $PY $G5/compare5.py --gpu2 $GPU2 --gpu3 $GPU3 --gpu4 $GPU4 --gpu5 $O --out $O/compare5.json > $O/compare5.txt 2>&1 \
    && st "GATE after retrains: $(grep -m1 HEADLINE $O/compare5.txt)" || st "compare5.py failed"
fi
# ---------------- 6. latency of the new systems and batched throughput (GPU alone)
if [ "$SKIP_E6" != 1 ] && [ ! -f $O/E6_DONE ]; then
  pgrep -f 'run_requests.py|train_ablate.py' > /dev/null && die "E6: the GPU is not idle"
  st "E6/throughput start (GPU alone) $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)"
  grep -v '^#' $JOBS | awk -F'\t' 'NF>=7 && $2=="s1"' | sort -u -t$'\t' -k1,1 | while IFS=$'\t' read -r name set eng opts bt est blk prio; do
    [ -s $O/e6/$name.gpu.json ] && continue
    o=(); for kv in $opts; do [ "$kv" = - ] || o+=(--opt "$kv"); done
    $PY $E/e6/latency.py --engine $eng "${o[@]}" --requests $Q/lat1000.jsonl --limit $LAT_N --warmup 20 --out $O/e6/$name.gpu.json \
      --per_request $O/e6/$name.per.jsonl >> $O/logs/e6.log 2>&1 || st "FAIL e6 $name"
  done
  for r in "joint crivo path=$CODE" "peropt peropt:PerOptionEngine path=$PS0"; do set -- $r
    [ -s $O/tp/$1.json ] || $PY $G5/throughput.py --engine $2 --opt $3 --requests $Q/lat1000.jsonl --limit $LAT_N --batches 1 8 32 128 \
      --passes 2 --out $O/tp/$1.json >> $O/logs/tp.log 2>&1 || st "FAIL throughput $1"
  done
  touch $O/E6_DONE; st "E6/throughput done"
fi
[ -f $O/counts/CPU_LANE_DONE ] || { st "waiting for the CPU census lane"; wait; }
st "ALL DONE"
