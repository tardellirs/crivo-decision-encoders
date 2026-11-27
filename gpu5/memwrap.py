"""Run a training script unchanged and report its peak GPU memory at exit (block 6 pilot; train_ablate.py logs none).

    python memwrap.py <out.json> a1a2/train_ablate.py <its arguments...>
Writes {"peak_alloc_gb", "peak_reserved_gb", "total_gb", "exit": "ok"|"error"} to out.json (also on failure).
"""
import atexit
import json
import runpy
import sys

out, script = sys.argv[1], sys.argv[2]
sys.argv = [script] + sys.argv[3:]
state = {"exit": "error"}


def report():
    rec = dict(state)
    try:
        import torch
        if torch.cuda.is_available():
            rec.update(peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30, peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30,
                       total_gb=torch.cuda.get_device_properties(0).total_memory / 2 ** 30)
    except Exception as e:  # noqa: BLE001
        rec["mem_error"] = repr(e)
    json.dump(rec, open(out, "w"))


atexit.register(report)
sys.path.insert(0, str(__import__("pathlib").Path(script).resolve().parent))
runpy.run_path(script, run_name="__main__")
state["exit"] = "ok"
