"""Batched throughput (R4.10; README §20 block 7): requests/s and questions/s of one engine's batch_call over a fixed
request set at several batch sizes (requests per call), GPU alone, device-synchronized, after warm-up. Complements E6
(one request at a time). Same weights for both readers: crivo engine (joint, released Crivo-32M v2) and
peropt:PerOptionEngine (per option, GPU-2 P_s0 = the released per-option seed 0).

    python throughput.py --engine crivo --opt path=<crivo-32m snapshot> --requests lat1000.jsonl --batches 1 8 32 128 \
        --passes 2 --out tp_joint.json
Output: per batch size and pass {seconds, req_per_s, q_per_s, unsupported, peak_mem_gb}; requests are processed in
file order in chunks of B (no sorting across chunks), so every batch size sees the same requests.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engines import make  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True); ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128]); ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--limit", type=int, default=1000)
    a = ap.parse_args()
    import torch
    reqs = [json.loads(l) for l in open(a.requests)][:a.limit]
    nq = sum(len(r["questions"]) for r in reqs)
    eng = make(a.engine, dict(o.split("=", 1) for o in a.opt))
    sync = getattr(eng, "sync", lambda: None)
    cuda = torch.cuda.is_available()
    eng.batch_call([(r["state"], r["questions"]) for r in reqs[:a.warmup]]); sync()
    out = {"engine": getattr(eng, "name", a.engine), "requests": len(reqs), "questions": nq,
           "gpu": torch.cuda.get_device_name(0) if cuda else "cpu", "runs": []}
    for p in range(a.passes):
        for B in (a.batches if p % 2 == 0 else list(reversed(a.batches))):
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter(); uns = 0
            for i in range(0, len(reqs), B):
                res = eng.batch_call([(r["state"], r["questions"]) for r in reqs[i:i + B]])
                uns += sum(isinstance(x, Exception) for x in res)
            sync(); s = time.perf_counter() - t
            rec = {"pass": p, "batch": B, "seconds": round(s, 3), "req_per_s": len(reqs) / s, "q_per_s": nq / s, "unsupported": uns,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None}
            out["runs"].append(rec); print(json.dumps(rec), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
