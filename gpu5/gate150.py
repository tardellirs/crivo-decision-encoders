"""Block 6 go/no-go (README §20, pre-registered 2026-11-26): extrapolate the whole second-size reader study from the pilot
and decide GO / SWITCH68 / STOP before any real run.

Pilot (run_gpu5b.sh): P<S> = train_reader5.py --stop_after 300 (true schedule), J<S> = train_ablate.py --grad_ckpt
--max_steps 300 (alone, uncapped, under memwrap.py), then each pilot checkpoint answers a spread sample of each eval set
(run_requests --shard 0/k, about 300 requests per set).

Model (all times measured on the box, extrapolated linearly):
  step time  = median over log lines with step >= 100 of eta_min * 60 / (total - step)  (P: true total; J: 300-step run)
  trainings  P: 3 seeds x 6,858 steps alone; J: 3 x 2,112 and Jcomp: 3 x 6,858 joint steps, x SHARE (1.3, GPU-3/4: a
             capped joint training beside an eval runs 1.26-1.33x slower) unless the joint peak memory exceeds the 0.6
             cap (then they run alone, x 1.0, and their evals run after them)
  evals      seconds/request per set x set size (pub15 13,358, btzsc500 11,000, s1_60 12,540, E4 6 x 2,833 for joint),
             x SHARE when beside a training
  wall       setup 0.35 h + pilot (measured) + P alone + max(joint trainings + last joint eval, eval lane) + 0.25 h
             (sweeps, scoring, fetch), x 1.10 margin
  cost       wall x PRICE (1.99 US$/h)
Decision: P pilot infeasible (exit 2: OOM at the micro-batch floor) or cost > CAP (45 US$) -> SWITCH68 (for size 150);
          for size 68 the same test gives GO68 or STOP. --add_jfresh adds 3 J-fresh runs at the second size (only if the
          author approved it after the session-A gate).

    python gate150.py --size 150 --pilot_dir results_gpu5b/pilot150 --out results_gpu5b/gate150.json [--cap 45] [--add_jfresh]
"""
import argparse
import json
import statistics
from pathlib import Path

SETS = {"pub15": 13358, "btzsc500": 11000, "s1_60": 12540}
E4N = 6 * 2833
STEPS_P = 6858
STEPS_J = 2112
SHARE = 1.3


def step_time(log):
    xs = []
    for l in open(log):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if "eta_min" in r and r.get("step", 0) >= 100 and r["total"] > r["step"]:
            xs.append(r["eta_min"] * 60 / (r["total"] - r["step"]))
    return statistics.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True); ap.add_argument("--pilot_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=float, default=45.0); ap.add_argument("--price", type=float, default=1.99)
    ap.add_argument("--add_jfresh", action="store_true"); ap.add_argument("--memfrac", type=float, default=0.6)
    a = ap.parse_args()
    d = Path(a.pilot_dir)
    res = {"size": a.size, "cap_usd": a.cap, "price": a.price}
    p_exit = (d / "P.exit").read_text().strip() if (d / "P.exit").exists() else "missing"
    res["P_exit"] = p_exit
    sP = step_time(d / "P.log.jsonl") if (d / "P.log.jsonl").exists() else None
    # J pilot: train_ablate logs to <out>.log.jsonl; total = 300 there, so use its own eta
    sJ = step_time(d / "J.log.jsonl") if (d / "J.log.jsonl").exists() else None
    mem = json.load(open(d / "J.mem.json")) if (d / "J.mem.json").exists() else {}
    pmem = None
    if (d / "P.log.jsonl").exists():
        pm = [json.loads(l).get("mem_gb") for l in open(d / "P.log.jsonl") if l.startswith("{")]
        pm = [x for x in pm if x is not None]
        pmem = max(pm) if pm else None
    ev = json.load(open(d / "evalrate.json")) if (d / "evalrate.json").exists() else {}
    res.update(sec_per_step_P=sP, sec_per_step_J=sJ, joint_peak_gb=mem.get("peak_reserved_gb"), gpu_gb=mem.get("total_gb"), P_peak_gb=pmem,
               eval_sec_per_request=ev)
    if p_exit != "0" or sP is None or sJ is None or not ev:
        why = (f"P infeasible (exit {p_exit}: OOM at the micro-batch floor)" if p_exit == "2" else
               f"pilot incomplete (P exit {p_exit}; step time P {sP}, J {sJ}; eval rates {'ok' if ev else 'missing'})")
        res.update(decision="SWITCH68" if a.size == "150" else "STOP", reason=why)
        json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res)); return
    joint_alone = bool(mem.get("peak_reserved_gb") and mem.get("total_gb") and mem["peak_reserved_gb"] > a.memfrac * mem["total_gb"] * 0.95)
    sh = 1.0 if joint_alone else SHARE
    tP = 3 * sP * STEPS_P
    n_jc = 3 * (2 if a.add_jfresh else 1)                     # Jcomp (and J-fresh) seeds at P's step count
    tJ = (3 * STEPS_J + n_jc * STEPS_P) * sJ * sh
    e_joint = sum(ev["joint"][k] * n for k, n in SETS.items()) + ev["joint"].get("e4", ev["joint"]["pub15"]) * E4N
    e_po = sum(ev["peropt"][k] * n for k, n in SETS.items())
    n_joint_evals = 6 + (3 if a.add_jfresh else 0)
    lane = (3 * e_po + (n_joint_evals - 1) * e_joint) * (1.0 if joint_alone else SHARE) + e_joint
    wall_joint = (tJ + lane) if joint_alone else max(tJ + e_joint, lane)
    pilot_h = float((d / "pilot_seconds").read_text()) / 3600 if (d / "pilot_seconds").exists() else 0.25
    hours = (0.35 + pilot_h + tP / 3600 + wall_joint / 3600 + 0.25) * 1.10
    cost = hours * a.price
    res.update(hours_P_alone=tP / 3600, hours_joint_trainings=tJ / 3600, hours_eval_lane=lane / 3600, joint_runs_alone=joint_alone,
               hours_total=hours, cost_usd=cost)
    if cost <= a.cap:
        res["decision"] = "GO150" if a.size == "150" else "GO68"
    else:
        res["decision"] = "SWITCH68" if a.size == "150" else "STOP"
    res["reason"] = f"extrapolated {hours:.1f} h = US${cost:.1f} vs cap US${a.cap:.0f}"
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
