#!/bin/bash
# GPU-5r, CPU part on a CPU-only VM (Verda CPU.16V.64G): venv, then cpu_lat1000.sh's protocol (16 threads, 1,000 lat1000
# requests, one at a time, 10 warm-up requests) for every system of Table 9. Output ~/results/gpu5r/e6cpu.
set -e
cd ~
apt-get -qq update >/dev/null 2>&1 || true; apt-get -qq install -y python3-venv tmux >/dev/null 2>&1 || true
[ -x ~/venv/bin/python ] || python3 -m venv ~/venv
~/venv/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -1
~/venv/bin/pip -q install "transformers==5.19.0" tokenizers safetensors huggingface_hub numpy scipy sentencepiece protobuf 2>&1 | tail -1
mkdir -p ~/results/gpu5r ~/req
bash ~/pareto/paper/exp/gpu5/cpu_lat1000.sh
