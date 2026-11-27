#!/bin/bash
# Revision 1 (R4.10, R5.6): CPU latency, 32M joint (released Crivo-32M) vs per-option P s0, 1,000 lat1000 requests,
# 16 threads, two alternating passes, nothing else running. Paired per request.
set -e
cd ~
python3 -m venv venv >/dev/null 2>&1 || true
~/venv/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -1
~/venv/bin/pip -q install transformers==5.19.0 tokenizers safetensors huggingface_hub numpy scipy sentencepiece protobuf 2>&1 | tail -1
CODE=$(~/venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('tardellirs/crivo-32m', revision='c14221dd5cb4953fa83dc40ccf3b90b37126668e'))")
E=~/pareto/paper/exp; O=~/lat; mkdir -p $O
{ echo "nproc $(nproc)"; lscpu | grep -m1 'Model name'; free -g | head -2; } > $O/cpu.txt
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=$E/common:$E/a1a2:$CODE
for pass in a b; do
  order="joint per"; [ $pass = b ] && order="per joint"
  for x in $order; do
    [ -s $O/$x.$pass.json ] && continue
    if [ $x = joint ]; then ~/venv/bin/python $E/e6/latency.py --engine crivo --opt path=$CODE --requests ~/lat1000.jsonl --limit 1000 --warmup 10 --threads 16 --out $O/joint.$pass.json --per_request $O/joint.$pass.per.jsonl
    else ~/venv/bin/python $E/e6/latency.py --engine peropt:PerOptionEngine --opt path=$HOME/P_s0 --opt request_batched=1 --requests ~/lat1000.jsonl --limit 1000 --warmup 10 --threads 16 --out $O/per.$pass.json --per_request $O/per.$pass.per.jsonl; fi
  done
done
touch $O/DONE
