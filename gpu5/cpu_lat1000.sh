#!/bin/bash
# GPU-5r, CPU part (Fable review item 9): the per-system CPU latency of Table 9 on all 1,000 lat1000 requests instead
# of the first 80, same protocol as GPU-3 (16 threads, CUDA hidden, one request at a time, 10 warm-up requests), on the
# Lambda box's AMD EPYC 7J13 (the CPU of the original table) once the GPU work has ended and nothing else runs.
set -uo pipefail
E=~/pareto/paper/exp; O=~/results/gpu5r/e6cpu; PY=~/venv/bin/python; LAT=~/req/lat1000.jsonl
mkdir -p $O; ST=~/results/gpu5r/STATUS; st(){ echo "$(date -u +%FT%TZ) $*" | tee -a $ST; }
pgrep -f 'run_requests.py|train_ablate.py|latency.py' > /dev/null && { st "CPU LAT: another job is running"; exit 1; }
export PYTHONPATH=~/pareto/kit:$E/common:$E/a1a2:$E/gpu5 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=""
$PY - <<'PY'
from huggingface_hub import snapshot_download as s
for r in ("tardellirs/crivo-17m", "tardellirs/crivo-68m", "tardellirs/crivo-150m", "tardellirs/crivo-400m", "tardellirs/crivo-1b",
          "MoritzLaurer/deberta-v3-large-zeroshot-v2.0", "cross-encoder/ettin-reranker-32m-v1"):
    print("ok", r, s(r))
print("ok", s("tardellirs/crivo-32m", revision="c14221dd5cb4953fa83dc40ccf3b90b37126668e"))
print("ok", s("tardellirs/crivo-32m-per-option-ablation", revision="f72f9cf2cff9c57f66ad173c9f9b3aecc5d77d50",
              allow_patterns=["seed0/*", "*.py", "README.md"]))
PY
snap(){ ls -d ~/.cache/huggingface/hub/models--${1//\//--}/snapshots/* | head -1; }
{ echo "nproc $(nproc)"; lscpu | grep -m1 'Model name'; free -g | head -2; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv; } > $O/cpu.txt 2>&1
export HF_HUB_OFFLINE=1
lat(){ local n=$1 eng=$2; shift 2; local o=(); for kv in "$@"; do o+=(--opt "$kv"); done
  [ -s $O/$n.json ] && return 0
  [ -s $LAT ] || { st "CPU LAT: $LAT missing"; exit 1; }
  $PY $E/e6/latency.py --engine $eng "${o[@]}" --requests $LAT --limit 1000 --warmup 10 --threads 16 --out $O/$n.json --per_request $O/$n.per.jsonl >> $O/lat.log 2>&1 || st "FAIL cpu lat $n"
  st "cpu lat done $n"; }
st "CPU LAT start: 16 threads, 1,000 lat1000 requests; $(grep -m1 'Model name' $O/cpu.txt | sed 's/  */ /g')"
CODE=$(snap tardellirs/crivo-32m); PS0=$(snap tardellirs/crivo-32m-per-option-ablation)/seed0
for m in 17m 68m 150m 400m 1b; do lat crivo-$m crivo path=$(snap tardellirs/crivo-$m); done
lat crivo-32m crivo path=$CODE
PYTHONPATH=$PYTHONPATH:$CODE lat crivo-32m-per-option peropt:PerOptionEngine path=$PS0 request_batched=1   # peropt imports model.py from the crivo-32m snapshot
lat reranker-32m reranker model=cross-encoder/ettin-reranker-32m-v1
lat nli-deberta-v3-large-zs2 nli model=$(snap MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
$PY $E/gpu3/e6_common.py --dir $O --out $O/summary.json > $O/summary.txt 2>&1
touch $O/DONE; st "CPU LAT DONE ($(head -1 $O/summary.txt))"
