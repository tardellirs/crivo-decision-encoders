#!/bin/bash
# GPU-5 session B (block 6; README §20; gpu5/README.md): the reader study at a second size on one A100 40 GB.
# Resumable. STATUS: ~/results/gpu5b/STATUS. Phases:
#   0  inputs md5 + offline build of ettin-reranker-150m-v1 / -68m-v1
#   1  PILOT at 150M (about 15 min): P150 = train_reader5.py --stop_after 300 (true schedule), alone; J150 =
#      train_ablate.py --grad_ckpt --max_steps 300, alone, under memwrap.py (peak memory); each pilot checkpoint
#      answers ~300 spread requests of every eval set (joint: crivo code=; per-option: PerOptionEngine --batch 32);
#      gate150.py -> GO150 | SWITCH68. On SWITCH68 the same pilot at 68M -> GO68 | STOP. STOP ends the session.
#   2  P<S> s0, s1, s2: train_reader5.py (exact micro-batches, --grad_ckpt), uncapped, each ALONE
#   3  J<S> s0-s2 (1 epoch, 2,112 steps) then Jcomp<S> s0-s2 (--epochs 4 --max_steps 6858/6860/6859): train_ablate.py
#      --grad_ckpt, CUDA_MEMFRAC 0.6 (or alone if the pilot's peak exceeds the cap), with one eval lane: P<S> evals, then
#      each joint checkpoint as it appears. [ADD_JFRESH=1: also Jfresh<S> s0-s2 on fresh500k, author-approved only.]
#   4  sweeps (GPU free), scoring, compare5.py --gpu5b
# Recipe at size S (pre-registered): the 32M grid's flags with the v2 stage-1 learning rates of that size (150M: lr 3e-5,
# head 3e-4; 68M: lr 6e-5, head 3e-4), base cross-encoder/ettin-reranker-<S>m-v1, sub150k, Crivo-400M KD logits,
# Brier 0.5, 24,576 tokens per step, max 128 items, max_len 2048, warmup 5%. Evals as the 32M arms (joint with E4).
set -uo pipefail
MAIN=$$
BOX=${BOX:-$HOME}; E=${E:-$BOX/pareto/paper/exp}; A=$E/a1a2; G5=$E/gpu5; TR=${TR:-$BOX/pareto/train}
D=${D:-$HOME/exp/a1a2}; F=${F:-$HOME/exp/fresh}; O=${O:-$HOME/results/gpu5b}; PY=${PY:-$HOME/venv/bin/python}
EV=${EV:-$HOME/evalsets}; E4=${E4:-$HOME/e4/req}; S1D=${S1D:-$HOME/s1arena/data}; S1C=${S1C:-$HOME/s1arena/code}
GPU2=${GPU2:-$HOME/exp/gpu2_ref}; GPU3=${GPU3:-$HOME/exp/gpu3_ref}; GPU4=${GPU4:-$HOME/exp/gpu4_ref}
GPU5=${GPU5:-$([ -d $HOME/results/gpu5/ev ] && echo $HOME/results/gpu5 || echo $HOME/exp/gpu5_ref)}   # session A's results (same box) or pushed refs
JMEM=${JMEM:-0.6}; SEEDS=${SEEDS:-0 1 2}; JSTEPS=${JSTEPS:-"0:6858 1:6860 2:6859"}; CAP=${CAP:-45}; ADD_JFRESH=${ADD_JFRESH:-0}
PILOT_STEPS=${PILOT_STEPS:-300}; PILOT_REQ=${PILOT_REQ:-300}; EXTRA_TRAIN=${EXTRA_TRAIN:-}; EXTRA_P=${EXTRA_P:-}; SERIAL_EVAL=${SERIAL_EVAL:-0}
FORCE_SIZE=${FORCE_SIZE:-}     # dry runs only: skip the gate decision
REV32=c14221dd5cb4953fa83dc40ccf3b90b37126668e
mkdir -p $O/ck $O/ev $O/logs
export HF_HUB_OFFLINE=1 PYTHONPATH=${KIT:-$BOX/pareto/kit}:$A:$G5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
ST=$O/STATUS
st(){ echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }
die(){ st "FAILED $*"; exit 1; }
snap(){ ls -d $HOME/.cache/huggingface/hub/models--${1//\//--}/snapshots/${2:-*} 2>/dev/null | head -1; }
CODE=${CODE:-$(snap tardellirs/crivo-32m ${REV32:0:8}*)}
[ -f $CODE/crivo.py ] && [ -f $CODE/model.safetensors ] || die "crivo-32m snapshot $REV32 missing (CODE=$CODE)"
G=$(cat $D/gold_only)
SUB="--train $D/sub150k.jsonl.gz --teacher $D/sub150k.t400.npz"
FRESH="--train $F/fresh500k.jsonl.gz --teacher $F/fresh500k.t400.npz"
base_of(){ echo ${BASE_OVERRIDE:-cross-encoder/ettin-reranker-${1}m-v1}; }
lr_of(){ case $1 in 150) echo "--lr 3e-5 --head_lr 3e-4";; 68) echo "--lr 6e-5 --head_lr 3e-4";; *) echo "--lr 1e-4 --head_lr 5e-4";; esac; }
common(){ echo "$(lr_of $1) --warmup 0.05 --max_len 2048 --max_tokens 24576 --max_items 128 --workers 6"; }

# ---------------- 0. inputs and prefetch
if [ ! -f $O/PREFETCH_OK ]; then
  grep -v -E 'fresh500k|req/|e4/' ${MD5LIST:-$G5/inputs.md5.box} > $O/md5.b; [ "$ADD_JFRESH" = 1 ] && grep fresh500k ${MD5LIST:-$G5/inputs.md5.box} >> $O/md5.b
  grep 'e4/req' ${MD5LIST:-$G5/inputs.md5.box} >> $O/md5.b
  $PY - "$BOX" $O/md5.b > $O/logs/md5.log 2>&1 <<'EOF' || die "input md5 mismatch (logs/md5.log)"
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
import sys; sys.path.insert(0, "$TR")
from model import build
for s in ("${SIZES_CHECK:-150 68}").split():
    b = "${BASE_OVERRIDE:-}" or f"cross-encoder/ettin-reranker-{s}m-v1"
    m, t = build(b); print("ok", b, sum(p.numel() for p in m.parameters()))
EOF
  touch $O/PREFETCH_OK; st "inputs md5 ok; prefetch ok: $(grep -c '^ok' $O/logs/prefetch.log) bases; GPU $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
fi
steps_of(){ for x in $JSTEPS; do [ "${x%%:*}" = "$1" ] && echo ${x#*:}; done; }
busy(){ pgrep -f 'run_requests.py|train_ablate.py|train_reader5.py' > /dev/null; }
is_po(){ [[ $1 == P* ]]; }
evalrate(){ # evalrate <pilot dir> <joint ck> <per-option ck>: seconds per request on ~PILOT_REQ spread requests per set
  $PY - "$1" "$2" "$3" "$CODE" "$EV" "$E4" "$PILOT_REQ" "$E" "$PY" <<'EOF'
import json, subprocess, sys, time, os
d, cj, cp, code, ev, e4, n, E, py = sys.argv[1:10]; n = int(n)
out = {"joint": {}, "peropt": {}}
sets = {"pub15": f"{ev}/pub15.jsonl", "btzsc500": f"{ev}/btzsc500.jsonl", "s1_60": f"{ev}/s1_60.jsonl", "e4": f"{e4}/orig.jsonl"}
for reader, eng, opts in (("joint", "crivo", ["--opt", f"path={cj}", "--opt", f"code={code}", "--batch", "64"]),
                          ("peropt", "peropt:PerOptionEngine", ["--opt", f"path={cp}", "--batch", "32"])):
    for k, f in sets.items():
        if reader == "peropt" and k == "e4":
            continue
        tot = sum(1 for _ in open(f)); k_ = max(1, tot // n)
        o = f"{d}/evalrate_{reader}_{k}.jsonl"
        if os.path.exists(o): os.remove(o)
        subprocess.run([py, f"{E}/common/run_requests.py", "--engine", eng, *opts, "--requests", f, "--out", o,
                        "--shard", f"0/{k_}"], check=True, capture_output=True)
        recs = [json.loads(l) for l in open(o)]
        # run_requests --batch records chunk time / chunk size per request: compute only, model loading excluded
        out[reader][k] = sum(r.get("total_wall_ms", 0) for r in recs) / 1000 / max(1, len(recs))
json.dump(out, open(f"{d}/evalrate.json", "w"), indent=1); print(json.dumps(out))
EOF
}
pilot(){ # pilot <size>
  local S=$1 d=$O/pilot$1 t0=$(date +%s) rc
  [ -s $d/gate.json ] && return 0
  mkdir -p $d; busy && die "a job is running before the pilot"
  st "pilot $S: P (train_reader5, $PILOT_STEPS steps of the true schedule), alone"
  $PY $G5/train_reader5.py --base $(base_of $S) $SUB $(common $S) --kd_gold_only "$G" --epochs 1 --grad_ckpt --stop_after $PILOT_STEPS \
    --seed 0 --out $d/P $EXTRA_TRAIN $EXTRA_P > $d/P.train.log 2>&1; rc=$?; echo $rc > $d/P.exit
  st "pilot $S: P exit $rc; $(grep '^{"step"' $d/P.train.log | tail -1 | cut -c1-200)"
  st "pilot $S: J (train_ablate --grad_ckpt, $PILOT_STEPS steps), alone, peak memory"
  $PY $G5/memwrap.py $d/J.mem.json $A/train_ablate.py --reader joint --base $(base_of $S) $SUB $(common $S) --kd_gold_only "$G" \
    --epochs 1 --max_steps $PILOT_STEPS --grad_ckpt --skip_oom --seed 0 --out $d/J $EXTRA_TRAIN > $d/J.train.log 2>&1 || st "pilot $S: J failed"
  st "pilot $S: J $(cat $d/J.mem.json 2>/dev/null)"
  [ "$rc" = 0 ] && [ -f $d/J/model.safetensors ] && evalrate $d $d/J $d/P > $d/evalrate.log 2>&1
  echo $(( $(date +%s) - t0 )) > $d/pilot_seconds
  $PY $G5/gate150.py --size $S --pilot_dir $d --out $d/gate.json --cap $CAP $([ "$ADD_JFRESH" = 1 ] && echo --add_jfresh) > $d/gate.log 2>&1
  st "GATE block 6 (pre-registered): $(python3 -c "import json;g=json.load(open('$d/gate.json'));print(g['decision'],'-',g.get('reason'))" 2>/dev/null || echo 'gate failed')"
}
# ---------------- 1. pilot and gate
if [ -n "$FORCE_SIZE" ]; then SIZE=$FORCE_SIZE; st "FORCE_SIZE=$SIZE (author decision 2026-11-26: size fixed at 150M, pilot and gate skipped; README §20.1 note)"
elif [ -f $O/SIZE ]; then SIZE=$(cat $O/SIZE)
else
  pilot 150
  dec=$($PY -c "import json;print(json.load(open('$O/pilot150/gate.json'))['decision'])" 2>/dev/null || echo SWITCH68)
  if [ "$dec" = GO150 ]; then SIZE=150
  else
    pilot 68
    dec=$($PY -c "import json;print(json.load(open('$O/pilot68/gate.json'))['decision'])" 2>/dev/null || echo STOP)
    [ "$dec" = GO68 ] && SIZE=68 || { st "STOP: block 6 not run ($($PY -c "import json;print(json.load(open('$O/pilot68/gate.json')).get('reason'))" 2>/dev/null)); nothing else runs"; st "ALL DONE"; exit 0; }
  fi
fi
echo $SIZE > $O/SIZE; S=$SIZE; B=$(base_of $S)
JOINT_ALONE=$($PY -c "import json;print(int(json.load(open('$O/pilot$S/gate.json')).get('joint_runs_alone', False)))" 2>/dev/null || echo 0)
MF=$JMEM; [ "$JOINT_ALONE" = 1 ] && MF=-
st "block 6 at ${S}M: base $B, $(lr_of $S); joint cap ${MF} (pilot peak decides)"
train(){ # train <arm> <seed> <memfrac|-> <script> args...
  local arm=$1 s=$2 mf=$3 sc=$4; shift 4; local out=$O/ck/${arm}_s$s log=$O/logs/${arm}_s$s.train.log
  [ -f $out/model.safetensors ] && { touch $out/TRAINED; return 0; }
  echo "$arm $s" > $O/TRAINING; st "train start $arm s$s"; local t=$(date +%s)
  if [ "$mf" = - ]; then $PY $sc "$@" --seed $s --out $out $EXTRA_TRAIN > $log 2>&1
  else CUDA_MEMFRAC=$mf $PY $sc "$@" --seed $s --out $out $EXTRA_TRAIN > $log 2>&1; fi
  local rc=$?; rm -f $O/TRAINING
  [ $rc = 0 ] && [ -f $out/model.safetensors ] || { st "FAIL train $arm s$s (exit $rc)"; return 1; }
  st "train done $arm s$s $(( $(date +%s) - t ))s $(grep -o '"saved".*' $log | sed 's/.*"steps"/"steps"/' | cut -c1-170)"
  grep -q '"saved".*"oom_skips": [1-9]' $log && { st "SKIPS $arm s$s (batches dropped by OOM)"; touch $out/SKIPS; }
  touch $out/TRAINED; return 0
}
run_set(){ local eng=$1 ev=$2 name=$3 req=$4; shift 4
  $PY $E/common/run_requests.py --engine $eng "$@" --requests $req --out $ev/$name.jsonl >> $ev/eval.log 2>&1; }
eval_ck(){ local arm=$1 s=$2 ck=$O/ck/${1}_s$2 ev=$O/ev/${1}_s$2 eng=crivo o set v
  { [ -f $ev/DONE ] || [ -f $ev/RAN ]; } && return 0
  mkdir $O/ev/${arm}_s$s.claim 2>/dev/null || return 0     # two lanes share the list
  if is_po $arm; then eng=peropt:PerOptionEngine; o=(--opt path=$ck --batch 32); else o=(--opt path=$ck --opt code=$CODE --batch 64); fi
  mkdir -p $ev/e4; st "eval start $arm s$s"
  for set in pub15 btzsc500 s1_60; do run_set $eng $ev $set $EV/$set.jsonl "${o[@]}"; done
  is_po $arm || for v in orig perm1 perm2 perm3 rev yn; do run_set $eng $ev e4/$v $E4/$v.jsonl "${o[@]}"; done
  touch $ev/RAN; st "eval ran $arm s$s"
}
score_ck(){ local arm=$1 ev=$O/ev/${1}_s$2
  $PY $A/score_pub.py --requests $EV/pub15.jsonl --results $ev/pub15.jsonl --out $ev/pub15.score.json > /dev/null 2>>$ev/eval.log
  $PY $E/btzsc/adapter.py score --requests $EV/btzsc500.jsonl --results $ev/btzsc500.jsonl --out $ev/btzsc500.score.json > /dev/null 2>>$ev/eval.log
  $PY $E/s1arena/adapter.py score --data $S1D --code $S1C --requests $EV/s1_60.jsonl --results $ev/s1_60.jsonl --out $ev/s1_60.score.json > /dev/null 2>>$ev/eval.log
  if ! is_po $arm; then $PY $E/e4/perturb.py flips --rows $E4/orig.jsonl --results $ev/e4 > /dev/null 2>>$ev/eval.log; [ -s $ev/e4/flips.json ] || return 1; fi
  [ -s $ev/pub15.score.json ] && [ -s $ev/btzsc500.score.json ] && [ -s $ev/s1_60.score.json ]
}
errs(){ $PY $E/gpu4/eff_errors.py "$@"; }
sweep_ck(){ local arm=$1 s=$2 ck=$O/ck/${1}_s$2 ev=$O/ev/${1}_s$2 eng=crivo o n pair pairs
  [ -f $ev/DONE ] && return 0
  if is_po $arm; then eng=peropt:PerOptionEngine; o=(--opt path=$ck --opt batch_size=8); else o=(--opt path=$ck --opt code=$CODE --opt batch_size=8); fi
  pairs="pub15:$EV/pub15.jsonl btzsc500:$EV/btzsc500.jsonl s1_60:$EV/s1_60.jsonl"
  is_po $arm || for v in orig perm1 perm2 perm3 rev yn; do pairs="$pairs e4/$v:$E4/$v.jsonl"; done
  for pair in $pairs; do
    n=$(errs $ev/${pair%%:*}.jsonl ${pair#*:})
    if [ "$n" != 0 ]; then st "sweep $arm s$s ${pair%%:*}: $n effective errors -> batch 1"; run_set $eng $ev ${pair%%:*} ${pair#*:} "${o[@]}"; fi
    n=$(errs $ev/${pair%%:*}.jsonl ${pair#*:}); [ "$n" = 0 ] || { st "FAIL $arm s$s ${pair%%:*}: $n effective errors after sweep"; return 1; }
  done
  score_ck $arm $s || { st "FAIL scoring $arm s$s"; return 1; }
  touch $ev/DONE; st "eval done $arm s$s (0 effective errors)"
}
waitck(){ while [ ! -f $O/ck/${1}_s$2/TRAINED ]; do kill -0 $MAIN 2>/dev/null || return 1; sleep 15; done; }
JARMS="J$S Jcomp$S"; [ "$ADD_JFRESH" = 1 ] && JARMS="$JARMS Jfresh$S"
jargs(){ case $1 in J$S) echo "$SUB --epochs 1";; Jcomp$S) echo "$SUB --epochs 4 --max_steps $(steps_of $2)";; Jfresh$S) echo "$FRESH --epochs 1 --max_steps $(steps_of $2)";; esac; }
# ---------------- 2. P<S>, each alone
for s in $SEEDS; do
  [ -f $O/ck/P${S}_s$s/model.safetensors ] && continue
  busy && die "another job is running before P$S s$s (it must train alone)"
  train P$S $s - $G5/train_reader5.py --base $B $SUB $(common $S) --kd_gold_only "$G" --epochs 1 --grad_ckpt $EXTRA_P || die "train P$S s$s"
done
# ---------------- 3. joint arms with the eval lane
if [ ! -f $O/JOINT_DONE ]; then
  lane(){ local s arm   # every eval, in order; a joint one waits for its checkpoint; claims let two lanes share the list
    for s in $SEEDS; do eval_ck P$S $s; done
    for arm in $JARMS; do for s in $SEEDS; do waitck $arm $s || return 1; [ -f $O/ck/${arm}_s$s/SKIPS ] || eval_ck $arm $s; done; done
  }
  rm -rf $O/ev/*.claim
  LP=""
  if [ "$SERIAL_EVAL" != 1 ] && [ "$MF" != - ]; then busy && die "a job is running before the joint block"; ( lane ) & LP=$!; fi
  for arm in $JARMS; do for s in $SEEDS; do
    train $arm $s $MF $A/train_ablate.py --reader joint --base $B $(jargs $arm $s) $(common $S) --kd_gold_only "$G" --grad_ckpt --skip_oom || die "train $arm s$s"
  done; done
  st "joint trainings done; second eval lane starts (GPU free of training)"
  if [ "$SERIAL_EVAL" = 1 ]; then lane || die "eval lane"
  else
    ( lane ) & L2=$!
    [ -z "$LP" ] && { ( lane ) & LP=$!; }
    wait $LP || die "eval lane"; wait $L2 || die "eval lane 2"
  fi
  for arm in $JARMS; do for s in $SEEDS; do
    if [ -f $O/ck/${arm}_s$s/SKIPS ]; then
      busy && die "a job is running before the $arm s$s retrain"
      st "retrain $arm s$s alone (uncapped): the capped run dropped batches"
      rm -rf $O/ck/${arm}_s$s.skipped; mv $O/ck/${arm}_s$s $O/ck/${arm}_s$s.skipped; [ -d $O/ev/${arm}_s$s ] && mv $O/ev/${arm}_s$s $O/ev/${arm}_s$s.skipped
      train $arm $s - $A/train_ablate.py --reader joint --base $B $(jargs $arm $s) $(common $S) --kd_gold_only "$G" --grad_ckpt --skip_oom || die "retrain $arm s$s"
      [ -f $O/ck/${arm}_s$s/SKIPS ] && { st "SKIPS persist for $arm s$s alone: report them"; mv $O/ck/${arm}_s$s/SKIPS $O/ck/${arm}_s$s/SKIPS_ALONE; }
      rm -rf $O/ev/${arm}_s$s.claim; eval_ck $arm $s
    fi
  done; done
  touch $O/JOINT_DONE
fi
# ---------------- 4. sweeps, scores, compare
rm -rf $O/ev/*.claim     # no lane is alive here: stale claims (after a crash) must not hide an unfinished eval
for s in $SEEDS; do eval_ck P$S $s; done; for arm in $JARMS; do for s in $SEEDS; do eval_ck $arm $s; done; done
for s in $SEEDS; do sweep_ck P$S $s || die "P$S s$s eval"; done
for arm in $JARMS; do for s in $SEEDS; do sweep_ck $arm $s || die "$arm s$s eval"; done; done
$PY $G5/compare5.py --gpu2 $GPU2 --gpu3 $GPU3 --gpu4 $GPU4 --gpu5 $GPU5 --gpu5b $O --size $S --out $O/compare5b.json > $O/compare5b.txt 2>&1 \
  && st "compare ($S M): $(grep -A3 "P$S-Jcomp$S" $O/compare5b.txt | head -4 | tr '\n' ' ' | cut -c1-300)" || st "compare5.py failed (run it on the Mac after fetch)"
st "ALL DONE"
