#!/bin/bash
# GPU-5 box setup (Lambda Stack Ubuntu, driver >= 570). Idempotent. gpu4/setup_gpu4.sh plus the comparator stack:
# gliclass 0.1.22 (--no-deps; its deps torch/transformers/sklearn/numpy are already pinned here), sentence-transformers
# 6.1.0 (Bekko's BekkoSentenceTransformer; tested with transformers 5.19.0), sentencepiece (UniMC's AlbertTokenizer).
# Prefetch at pinned revisions. google/gemma-3-1b-it is gated: HF_TOKEN must be in the environment of THIS script only
# (launch.sh passes it on the ssh command line from the Mac's token file; nothing is written to the box).
#   SESSION=a (default): 32M bases, crivo-32m c14221dd, per-option ablation seed0, every jobs5.tsv model
#   SESSION=b: crivo-32m c14221dd + ettin-reranker-150m-v1 + ettin-reranker-68m-v1 (block 6)
set -euo pipefail
cd ~
SESSION=${SESSION:-a}
sudo -n true 2>/dev/null && SUDO=sudo || SUDO=
$SUDO apt-get -qq update >/dev/null 2>&1 || true; $SUDO apt-get -qq install -y python3-venv tmux rsync pigz >/dev/null 2>&1 || true
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
export PATH="$HOME/.local/bin:$PATH"
if [ -x ~/venv/bin/python ] && ! ~/venv/bin/python -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null; then rm -rf ~/venv; fi
[ -x ~/venv/bin/python ] || uv venv --seed --python 3.12 ~/venv
P=~/venv/bin/pip
$P -q install -U pip setuptools wheel
$P -q install torch --index-url https://download.pytorch.org/whl/cu128
$P -q install "transformers==5.19.0" safetensors accelerate datasets pyarrow pandas numpy scipy scikit-learn \
  huggingface_hub sentencepiece protobuf tiktoken pyyaml pydantic httpx "sentence-transformers==6.1.0" tqdm
$P -q install "gliclass==0.1.22" --no-deps
$P -q install -e ~/pareto/kit --no-deps
export HF_HUB_DISABLE_XET=1
# request files pushed gzipped by launch.sh (md5 of the decompressed files is checked by run_gpu5.sh)
for f in ~/req/s1_all.jsonl ~/req/btzsc_full.jsonl; do [ -s $f ] || { [ -s $f.gz ] && gzip -dc $f.gz > $f; }; done
SESSION=$SESSION ~/venv/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download as s
W = ["*.json", "*.safetensors", "*.py", "*.txt", "*.model", "tokenizer*", "spm*", "spiece*", "special_tokens_map.json", "vocab*", "merges*"]
if os.environ["SESSION"] == "r":   # GPU-5r: J-fresh seeds 3-4 + Qwen3-0.6B chat readout
    todo = [("tardellirs/crivo-32m", "c14221dd5cb4953fa83dc40ccf3b90b37126668e", W),
            ("cross-encoder/ettin-reranker-32m-v1", None, W),
            ("jhu-clsp/ettin-encoder-32m", None, W + ["*.bin"]),
            ("tardellirs/crivo-32m-per-option-ablation", "f72f9cf2cff9c57f66ad173c9f9b3aecc5d77d50", ["seed0/*", "*.py", "README.md"]),
            ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", W)]
elif os.environ["SESSION"] == "b":
    todo = [("tardellirs/crivo-32m", "c14221dd5cb4953fa83dc40ccf3b90b37126668e", W),
            ("cross-encoder/ettin-reranker-150m-v1", "025501c4e0f9bbeb4c5b198318e0089ff061cc14", W),
            ("cross-encoder/ettin-reranker-68m-v1", "d166fa88ddde3c42bc3ee92f7df476d941c8204a", W)]
else:
    todo = [("tardellirs/crivo-32m", "c14221dd5cb4953fa83dc40ccf3b90b37126668e", W),
            ("cross-encoder/ettin-reranker-32m-v1", None, W),
            ("jhu-clsp/ettin-encoder-32m", None, W + ["*.bin"]),                       # weights are pytorch_model.bin only
            ("tardellirs/crivo-32m-per-option-ablation", "f72f9cf2cff9c57f66ad173c9f9b3aecc5d77d50", ["seed0/*", "*.py", "README.md"]),
            ("hotchpotch/bekko-system-one-v0-17m", "b886a1f9b91f4e8368d7830080d52d955e2c8dfa", ["*.json", "*.py", "0_BekkoInference/**", "requirements.txt"]),
            ("hotchpotch/bekko-system-one-v0-68m", "ab7685f23e5edbc1acb12ced4f2c4e12591efa69", ["*.json", "*.py", "0_BekkoInference/**", "requirements.txt"]),
            ("hotchpotch/bekko-system-one-v0-400m", "1960df5602bd93cc8d336fdebd9fb68a30926e13", ["*.json", "*.py", "0_BekkoInference/**", "requirements.txt"]),
            ("Lukitaduarte/dinah-1", "b518a5e773597a00b13cfdae928ca1fd65c208f1", ["*.json", "*.py", "model.safetensors", "onnx/model_int8.onnx", "calculator/*", "LICENSE", "tokenizer*", "special_tokens_map.json"]),
            ("knowledgator/gliclass-instruct-large-v1.0", "825e5478c1bf4bffbf297690517097ccbdb2e006", W),
            ("knowledgator/gliclass-instruct-base-v1.0", "4f6a108b08a5537f395521d19b5073e197923dd3", W),
            ("answerdotai/ModernBERT-Large-Instruct", "9943452941e79c8c35ede72e78a38a8175a79bb5", W),
            ("IDEA-CCNL/Erlangshen-UniMC-Albert-235M-English", "e3aeebc7bd475d559bd0cbd8d17abf4e159d1260", W + ["*.bin"]),
            ("MoritzLaurer/deberta-v3-large-zeroshot-v2.0", None, W),                  # as GPU-1: main
            ("facebook/bart-large-mnli", None, W),
            ("google/gemma-3-1b-it", "dcc83ea841ab6100d6b47a070329e1ba4cf78752", W)]   # gated: HF_TOKEN
for r, rev, pat in todo:
    try:
        print("ok", r, rev, s(r, revision=rev, allow_patterns=pat), flush=True)
    except Exception as e:  # noqa: BLE001
        print("FAIL", r, rev, repr(e)[:200], flush=True)
PY
# Bekko's remote code, fetched once online (HF_HUB_OFFLINE=1 later reuses the modules cache)
[ "$SESSION" = a ] && ~/venv/bin/python - <<'PY'
from transformers.dynamic_module_utils import get_class_from_dynamic_module as g
for size, rev in (("17m", "b886a1f9b91f4e8368d7830080d52d955e2c8dfa"), ("68m", "ab7685f23e5edbc1acb12ced4f2c4e12591efa69"),
                  ("400m", "1960df5602bd93cc8d336fdebd9fb68a30926e13")):
    print("ok bekko code", size, g("inference_v0.BekkoSentenceTransformer", f"hotchpotch/bekko-system-one-v0-{size}", revision=rev))
PY
~/venv/bin/python -c "import torch, transformers, sentence_transformers, gliclass; print('ok', torch.__version__, torch.cuda.get_device_name(0), transformers.__version__, sentence_transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
