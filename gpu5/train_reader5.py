"""GPU-5 reader-study trainer at 150M / 68M (README §20, block 6): a1a2/train_ablate.py with ONE change for the
per-option reader: each optimizer step is computed in exact micro-batches (po32/train_po.run_step) instead of one flat
padded batch.

Identical to train_ablate.py (code imported from it where possible):
  - rows, teacher logits, gold-only prefixes, option shuffling and the state budget rule (train_ablate.PerOptRows);
  - the STEP COMPOSITION: train_ablate.batches(rows, a, seed + epoch, peropt=True), i.e. the per-option length
    estimate under --max_tokens (24,576), so a step holds the same questions as the 32M P arm and the step count is
    the same (6,858 / 6,860 / 6,859 ... on sub150k; gpu5/steps.py);
  - the loss (CE + w*Brier with KD alpha 0.5, tau 2 / 1; po32 loss_rows == train.loss_fn per row, step loss = mean over
    the step's questions), AdamW (0.9, 0.98, eps 1e-6, wd 0.01 on >=2-D non-norm encoder weights), head LR, warmup +
    linear decay over min(per_epoch * epochs, max_steps), grad-norm clip 1.0, bf16 autocast, save format and metadata.
What changes: train_ablate's per-option step pads every sequence of the step to the longest one (5.2 padded tokens per
real token on sub150k, README §19) and does not fit a 150M encoder in 40 GB. Here the step's questions are packed into
length-sorted micro-batches of whole questions under --micro_tokens padded tokens; a question larger than that gets
the two-pass exact gradient (no-grad logits -> dL/dz -> recompute chunks with grad). The gradient equals the one-batch
gradient up to float reduction order (gpu5/dry/check_mb.py, fp32 CPU). No batch is dropped: on CUDA OOM the step is
redone with the micro budget halved (oom_retry); below --min_micro_tokens the run exits with code 2.
Joint arms at 150M / 68M use a1a2/train_ablate.py itself with --grad_ckpt (unchanged code; same gradients).

    python train_reader5.py --reader peropt --base cross-encoder/ettin-reranker-150m-v1 --train sub150k.jsonl.gz \
        --teacher sub150k.t400.npz --kd_gold_only "$(cat gold_only)" --out ck/P150_s0 --seed 0 --lr 3e-5 --head_lr 3e-4 \
        --grad_ckpt [--max_steps 300]   (a pilot: same schedule length unless --max_steps)
Log lines add mem_gb (peak torch.cuda.max_memory_allocated since the previous line), pad_ratio, micro and twopass.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "a1a2")); sys.path.insert(0, str(EXP / "po32"))
import train_ablate as TA  # noqa: E402
import train_po as TP  # noqa: E402
T = TA.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", choices=["peropt"], default="peropt")
    ap.add_argument("--base", default="cross-encoder/ettin-reranker-150m-v1")
    ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--head_lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=2048); ap.add_argument("--max_tokens", type=int, default=24576)
    ap.add_argument("--max_items", type=int, default=128); ap.add_argument("--brier", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--teacher"); ap.add_argument("--kd_alpha", type=float, default=0.5)
    ap.add_argument("--kd_tau_multi", type=float, default=2.0); ap.add_argument("--kd_tau_bin", type=float, default=1.0)
    ap.add_argument("--kd_gold_only", default="t1/,extra/home,bekko/bpomp")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--micro_tokens", type=int, default=49152, help="padded tokens per with-grad micro-batch")
    ap.add_argument("--nograd_tokens", type=int, default=131072, help="padded tokens per no-grad chunk (two-pass)")
    ap.add_argument("--min_micro_tokens", type=int, default=4096)
    ap.add_argument("--stop_after", type=int, default=0, help="pilot: stop (and save) after N steps WITHOUT changing the schedule")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = TA.build(a.base)
    if a.grad_ckpt:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(dev).train()
    enc = TA.Encoder(tok)
    rows = T.read_rows(a.train)
    teacher = None
    if a.teacher:
        teacher = T.Teacher(a.teacher); assert len(teacher) == len(rows)
        for i, r in enumerate(rows):
            r["_t"] = i
    if a.limit:
        rows = rows[:a.limit]
    gold = tuple(x for x in a.kd_gold_only.split(",") if x)
    ds = TA.PerOptRows(rows, enc, a.max_len, shuffle_options=True, teacher=teacher, alpha=a.kd_alpha, gold_only=gold)
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    decay = [p for n, p in model.encoder.named_parameters() if p.ndim >= 2 and "norm" not in n]
    nodecay = [p for n, p in model.encoder.named_parameters() if not (p.ndim >= 2 and "norm" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "lr": a.lr, "weight_decay": a.wd}, {"params": nodecay, "lr": a.lr, "weight_decay": 0.0},
                             {"params": head, "lr": a.head_lr, "weight_decay": 0.0}], betas=(0.9, 0.98), eps=1e-6, fused=dev == "cuda")
    base_lrs = [g["lr"] for g in opt.param_groups]
    per_epoch = len(TA.batches(rows, a, a.seed, True))
    total = int(per_epoch * a.epochs)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(total * a.warmup))
    print(json.dumps({"reader": a.reader, "trainer": "train_reader5 (exact micro-batches)", "rows": len(rows), "steps": total,
                      "per_epoch": per_epoch, "base": a.base, "brier": a.brier, "kd": bool(a.teacher), "seed": a.seed,
                      "micro_tokens": a.micro_tokens}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    log = open(str(a.out) + ".log.jsonl", "a")
    step, t0, run, toks, pads = 0, time.time(), defaultdict(float), 0, 0
    tok_total, q_total, t_start, oom_retry, micro, proc_total = 0, 0, time.time(), 0, a.micro_tokens, 0
    good_since = 0
    pad_id = tok.pad_token_id
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stop = a.stop_after or total
    for ep in range(math.ceil(a.epochs)):
        loader = DataLoader(ds, batch_sampler=TA.batches(rows, a, a.seed + ep, True), collate_fn=TP.keep_list,
                            num_workers=a.workers, prefetch_factor=4 if a.workers else None)
        for qs in loader:
            if step >= total or step >= stop:
                break
            if not qs:
                continue
            tries = 0
            while True:
                try:
                    loss_sum, _, _, st = TP.run_step(model, qs, a, micro, dev, pad_id, step, train=True)
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); oom_retry += 1; tries += 1
                    micro //= 2; good_since = 0
                    print(json.dumps({"oom_retry": step, "micro_tokens": micro}), flush=True)
                    if micro < a.min_micro_tokens or tries > 4:
                        print(json.dumps({"fatal": "OOM at the micro-batch floor", "step": step}), flush=True)
                        sys.exit(2)
            good_since += 1
            if micro < a.micro_tokens and good_since >= 200:
                micro = a.micro_tokens
            frac = step / warm if step < warm else max(0.0, (total - step) / max(1, total - warm))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * frac
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            run["loss"] += loss_sum / len(qs); run["n"] += 1; run["q"] += len(qs); run["mb"] += st["mb"]; run["tp"] += st["twopass_q"]
            real = sum(len(it[0]) for x in qs for it in x[0])   # = train_ablate's attention_mask.sum() of the flat batch
            toks += real; pads += st["pad"]; tok_total += real; q_total += len(qs); proc_total += st["tok"]
            if step % 50 == 0 or step == total or step == stop:
                el = time.time() - t0
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None
                rec = {"step": step, "total": total, "loss": run["loss"] / run["n"], "gn": float(gn), "q_per_s": run["q"] / el,
                       "tok_per_s": toks / el, "pad_ratio": pads / max(1, toks), "micro": run["mb"] / run["n"], "twopass": int(run["tp"]),
                       "oom_skips": 0, "oom_retry": oom_retry, "mem_gb": mem, "eta_min": (total - step) * el / max(1, run["n"]) / 60}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                run, toks, pads, t0 = defaultdict(float), 0, 0, time.time()
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()
    tot = {"tokens_total": tok_total, "questions_total": q_total, "train_seconds": round(time.time() - t_start, 1),
           "total_planned": total, "oom_retry": oom_retry, "tokens_processed": proc_total, "trainer": "gpu5/train_reader5.py"}
    T.save(model, tok, a.out, {"base": a.base, "step": step, "reader": "peropt", "oom_skips": 0, **tot, "args": vars(a)})
    print(json.dumps({"saved": a.out, "steps": step, "oom_skips": 0, **tot}), flush=True)


if __name__ == "__main__":
    main()
