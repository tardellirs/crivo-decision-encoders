#!/bin/bash
# GPU-5 launch on a box you started yourself (this script never creates or terminates an instance). From the Mac,
# under caffeinate (GPU never idle: keep the 10-minute monitor going from the first rsync):
#   caffeinate -dims bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> [a]     session A: push, setup, tmux gpu5
#   caffeinate -dims bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> b        session B (block 6): push, setup, tmux gpu5b
#   bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> status [a|b]              STATUS tail, GPU use, last train line
#   bash pareto/paper/exp/gpu5/launch.sh ubuntu@<ip> fetch [a|b]               -> paper/exp/results_gpu5{,b}/ (+ md5 check)
# HF_TOKEN (gemma-3-1b-it is gated) is read from ~/.cache/huggingface/token and handed to setup_gpu5.sh on stdin;
# it is not written on the box and never appears on a command line.
set -euo pipefail
H=$1; WHAT=${2:-a}; SES=${3:-a}
case $WHAT in a|b|r) SES=$WHAT; WHAT=start;; esac
P=${PARETO:-<local-pareto-dir>}; X=$P/paper/exp; I=$X/gpu3/inputs; G5=$X/gpu5
SSH="${SSH_CMD:-ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15}"   # SSH_CMD: e.g. add -J <jump host>
R=gpu5; [ $SES = b ] && R=gpu5b; [ $SES = r ] && R=gpu5r
case $WHAT in
status)
  $SSH $H "tail -14 ~/results/$R/STATUS; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; f=\$(ls -t ~/results/$R/logs/*.train.log 2>/dev/null | head -1); [ -n \"\$f\" ] && { echo \$f; grep '^{\"step\"' \$f | tail -1; }; ls ~/results/$R/inf/*/*.done 2>/dev/null | wc -l"; exit 0;;
fetch)
  mkdir -p $X/results_$R
  rsync -a -e "$SSH" $H:results/$R/ $X/results_$R/
  $SSH $H "cd ~/results/$R && find . -type f -print0 | xargs -0 md5sum" > $X/results_$R/box.md5
  python3 - $X/results_$R <<'PY'
import hashlib, os, sys
bad = n = 0
for line in open(os.path.join(sys.argv[1], "box.md5")):
    h, f = line.split(None, 1); f = os.path.join(sys.argv[1], f.strip()); n += 1
    m = hashlib.md5()
    if os.path.exists(f):
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                m.update(b)
    if not os.path.exists(f) or m.hexdigest() != h:
        bad += 1; print("BAD", f)
print(f"md5: {n - bad}/{n} files ok" + ("" if not bad else "  -> fetch again before terminating"))
PY
  exit 0;;
esac
$SSH $H 'mkdir -p ~/pareto ~/exp/a1a2 ~/exp/fresh ~/exp/gpu2_ref ~/exp/gpu3_ref ~/exp/gpu4_ref ~/exp/gpu5_ref ~/evalsets ~/e4/req ~/req ~/s1arena ~/results'
rsync -az -e "$SSH" --exclude work --exclude '__pycache__' --exclude '*.log' $P/train $P/kit $H:pareto/
rsync -az -e "$SSH" --exclude '__pycache__' --exclude 'audit_raw' --exclude 'results_*' --exclude 'stats' --exclude 'e5' \
  --exclude 'gpu3/inputs' --exclude 'gpu5/inputs' --exclude 'gpu5/counts' --exclude 'po32/dry' --exclude 'gpu5/dry/out' $X $H:pareto/paper/   # code only
rsync -az -e "$SSH" $I/sub150k.jsonl.gz $I/sub150k.t400.npz $I/gold_only $H:exp/a1a2/
rsync -az -e "$SSH" $I/evalsets/ $H:evalsets/
rsync -az -e "$SSH" $X/stats/gpu1/ext/s1arena_data/ $H:s1arena/data/
rsync -az -e "$SSH" $X/stats/gpu1/ext/s1arena_code/ $H:s1arena/code/
rsync -az -e "$SSH" --include '*/' --include '*.score.json' --include 'flips.json' --include 'DONE' --exclude '*' $X/results_gpu2/ev $H:exp/gpu2_ref/
rsync -az -e "$SSH" --include '*/' --include '*.score.json' --include 'flips.json' --include 'DONE' --include 'config.json' --exclude '*' $X/results_gpu3/ev $X/results_gpu3/ck $H:exp/gpu3_ref/
rsync -az -e "$SSH" --include '*/' --include '*.score.json' --include 'DONE' --include 'config.json' --exclude '*' $X/results_gpu4/ev $X/results_gpu4/ck $H:exp/gpu4_ref/
rsync -az -e "$SSH" $I/e4/ $H:e4/req/
if [ $SES = b ] && [ -d $X/results_gpu5/ev ]; then   # session A's score files, for compare5.py on the box (new box only)
  rsync -az -e "$SSH" --include '*/' --include '*.score.json' --include 'flips.json' --include 'DONE' --include 'config.json' --exclude '*' \
    $X/results_gpu5/ev $X/results_gpu5/ck $H:exp/gpu5_ref/
fi
if [ $SES = a ] || [ $SES = r ] || [ "${ADD_JFRESH:-0}" = 1 ]; then
  rsync -az -e "$SSH" $G5/inputs/fresh/fresh500k.jsonl.gz $G5/inputs/fresh/fresh500k.t400.npz $H:exp/fresh/
fi
if [ $SES = a ] || [ $SES = r ]; then
  rsync -az -e "$SSH" $I/lat1000.jsonl $H:req/
  for f in s1_all btzsc_full; do   # 167 + 427 MB -> ~60 MB gzipped (decompressed by setup_gpu5.sh; md5 checked by run_gpu5.sh)
    [ -s $G5/inputs/req/$f.jsonl.gz ] || { mkdir -p $G5/inputs/req; gzip -c $X/stats/gpu1/req/$f.jsonl > $G5/inputs/req/$f.jsonl.gz; }
    rsync -az -e "$SSH" $G5/inputs/req/$f.jsonl.gz $H:req/
  done
fi
# the token travels on stdin (not on a command line, not in a file on the box)
cat ~/.cache/huggingface/token 2>/dev/null | $SSH $H "read -r HF_TOKEN; export HF_TOKEN; SESSION=$SES bash ~/pareto/paper/exp/gpu5/setup_gpu5.sh > ~/setup_gpu5$SES.log 2>&1; grep -E '^(ok|FAIL)' ~/setup_gpu5$SES.log | tail -20"
if [ $SES = a ]; then
  $SSH $H 'mkdir -p ~/results/gpu5; tmux new -d -s gpu5 "bash ~/pareto/paper/exp/gpu5/run_gpu5.sh > ~/results/gpu5/run.log 2>&1"'
elif [ $SES = r ]; then   # GPU-5r: J-fresh s3-s4 (blocks 2 and 3 empty), Qwen chat jobs only, no CPU lane, no E6
  $SSH $H 'mkdir -p ~/results/gpu5r; tmux new -d -s gpu5r "O=~/results/gpu5r FSEEDS=\"3 4\" NSEEDS=\" \" JOBS=~/pareto/paper/exp/gpu5/jobs5r.tsv SKIP_CPU_LANE=1 SKIP_E6=1 INF_LANES=2 bash ~/pareto/paper/exp/gpu5/run_gpu5.sh > ~/results/gpu5r/run.log 2>&1"'
else
  $SSH $H "mkdir -p ~/results/gpu5b; tmux new -d -s gpu5b 'FORCE_SIZE=${FORCE_SIZE:-} ADD_JFRESH=${ADD_JFRESH:-0} CAP=${CAP:-45} bash ~/pareto/paper/exp/gpu5/run_gpu5b.sh > ~/results/gpu5b/run.log 2>&1'"
fi
$SSH $H "sleep 90; tail -5 ~/results/$R/STATUS; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
