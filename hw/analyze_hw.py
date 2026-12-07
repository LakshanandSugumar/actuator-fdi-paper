#!/usr/bin/env python3
"""Turn a hardware campaign's logs into Section VI: Table (tab:hw), ROC figure, and a JSON of every number.

Input (one folder per campaign, e.g. hw_logs/2026-12-10/):
  *.csv        logs from actuator-foc-testbed `run_test.py` (columns = host LOG_FIELDS:
               host_t, joint_t_us, pos, vel, iq, iq_ref, id, vbus, tau_ext, residual_v, mode,
               faults, temp_c, cmd_pos, cmd_vel, cmd_torque)
  trials.csv   one row per log:  file,fault,t_inject_s,notes
               fault in: none, enc_unplug, magnet_shift, enc_freeze, enc_offset, phase_open,
                         coll_slow, coll_med, coll_fast, payload
               t_inject_s = injection time in seconds of joint time from the start of the log
               (firmware-injected faults: from the injection flag; physical ones: from the sync line).
               Leave empty for `none` (normal-operation runs used for false alarms).

Classification follows Sec. V of the paper, using the firmware's fault bits:
  ENC bits (ENC_FLAG | ENC_JUMP | ENC_MODEL) first  -> ENC  (the current firmware has no pulse test,
                                                       so PHASE cannot be told apart: reported ENC/PHASE)
  COLLISION bit only -> COLL, or LOAD if |tau_ext| stays above the collision threshold for T_coll after the alarm.

Outputs:
  <out>/hw_results.json    every number (latencies, confusion counts, false alarms, AUCs)
  <out>/hw_table.tex       rows for Table tab:hw (paste between \\midrule lines, or \\input)
  <out>/hw_roc.pdf         ROC of r_v (encoder faults) and r_m (collisions) vs normal operation

    python hw/analyze_hw.py hw_logs/2026-12-10 --out hw/results
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

FAULT_ENC_FLAG, FAULT_ENC_JUMP, FAULT_ENC_MODEL = 1 << 3, 1 << 4, 1 << 5
FAULT_COLLISION = 1 << 7
ENC_BITS = FAULT_ENC_FLAG | FAULT_ENC_JUMP | FAULT_ENC_MODEL

EXPECTED = {"enc_unplug": "ENC", "magnet_shift": "ENC", "enc_freeze": "ENC", "enc_offset": "ENC",
            "phase_open": "PHASE", "coll_slow": "COLL", "coll_med": "COLL", "coll_fast": "COLL",
            "payload": "LOAD"}
ROWS = [("Encoder unplug", ["enc_unplug"]), ("Magnet shift", ["magnet_shift"]),
        ("Injected freeze", ["enc_freeze", "enc_offset"]), ("Phase open", ["phase_open"]),
        ("Collision (slow)", ["coll_slow"]), ("Collision (medium)", ["coll_med"]),
        ("Collision (fast)", ["coll_fast"]), ("Payload step", ["payload"])]


def load_log(path):
    with open(path) as f:
        r = csv.DictReader(f)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k in cols:
                cols[k].append(row[k])
    out = {}
    for k, v in cols.items():
        try:
            out[k] = np.asarray(v, dtype=float)
        except ValueError:
            pass
    out["t"] = (out["joint_t_us"] - out["joint_t_us"][0]) * 1e-6
    out["faults"] = out["faults"].astype(np.int64)
    return out


def classify(log, t_inj, coll_thresh, t_coll, window):
    """First alarm after t_inj: (class or None, latency s)."""
    t, f = log["t"], log["faults"]
    idx = np.nonzero((t >= t_inj) & (t <= t_inj + window) & ((f & (ENC_BITS | FAULT_COLLISION)) != 0))[0]
    if idx.size == 0:
        return None, None
    i = idx[0]
    lat = float(t[i] - t_inj)
    # ENC takes precedence if it fires within T_coll of the first alarm (Sec. V, step 2)
    win = (t >= t[i]) & (t <= t[i] + t_coll)
    if np.any(f[win] & ENC_BITS):
        return "ENC/PHASE", lat
    held = np.abs(log["tau_ext"][win]) > coll_thresh
    return ("LOAD" if held.size and held.all() else "COLL"), lat


def false_alarms(log):
    """Rising edges of ENC or COLLISION bits in a normal-operation log."""
    a = (log["faults"] & (ENC_BITS | FAULT_COLLISION)) != 0
    return int(np.count_nonzero(a[1:] & ~a[:-1]) + int(a[0]))


def windows_max(x, t, length):
    """Max |x| over consecutive windows of `length` seconds (negatives for ROC)."""
    out, start = [], t[0]
    while start + length <= t[-1]:
        m = (t >= start) & (t < start + length)
        if m.any():
            out.append(float(np.max(np.abs(x[m]))))
        start += length
    return out


def roc(pos, neg):
    thr = np.unique(np.concatenate([pos, neg, [np.inf]]))[::-1]
    tpr = np.array([np.mean(np.asarray(pos) >= h) for h in thr])
    fpr = np.array([np.mean(np.asarray(neg) >= h) for h in thr])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("hw/results"))
    ap.add_argument("--coll-thresh", type=float, default=0.08, help="firmware collision_nm [Nm]")
    ap.add_argument("--t-coll", type=float, default=0.040, help="COLL/LOAD persistence time [s]")
    ap.add_argument("--window", type=float, default=1.0, help="max detection window after injection [s]")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    trials = list(csv.DictReader(open(a.logdir / "trials.csv")))
    per, normal_h, n_fa = [], 0.0, 0
    rv_pos, rm_pos, rv_neg, rm_neg = [], [], [], []
    for tr in trials:
        log = load_log(a.logdir / tr["file"])
        fault = tr["fault"].strip()
        if fault == "none":
            normal_h += (log["t"][-1] - log["t"][0]) / 3600
            n_fa += false_alarms(log)
            rv_neg += windows_max(log["residual_v"], log["t"], a.window)
            rm_neg += windows_max(log["tau_ext"], log["t"], a.window)
            continue
        t_inj = float(tr["t_inject_s"])
        cls, lat = classify(log, t_inj, a.coll_thresh, a.t_coll, a.window)
        m = (log["t"] >= t_inj) & (log["t"] <= t_inj + a.window)
        if EXPECTED[fault] in ("ENC", "PHASE"):
            rv_pos.append(float(np.max(np.abs(log["residual_v"][m]))))
        if EXPECTED[fault] in ("COLL", "LOAD"):
            rm_pos.append(float(np.max(np.abs(log["tau_ext"][m]))))
        per.append({"file": tr["file"], "fault": fault, "expected": EXPECTED[fault], "class": cls,
                    "latency_ms": None if lat is None else 1e3 * lat})

    def correct(p):
        if p["class"] is None:
            return False
        if p["class"] == "ENC/PHASE":
            return p["expected"] in ("ENC", "PHASE")
        return p["class"] == p["expected"]

    rows, tex = [], []
    for label, faults in ROWS:
        ps = [p for p in per if p["fault"] in faults]
        if not ps:
            tex.append(f"{label} & -- & -- & -- & -- \\\\")
            continue
        lats = [p["latency_ms"] for p in ps if p["latency_ms"] is not None]
        ok = sum(correct(p) for p in ps)
        miss = sum(p["class"] is None for p in ps)
        lat_s = f"{np.median(lats):.1f} / {np.max(lats):.1f} ms" if lats else "--"
        rows.append({"row": label, "trials": len(ps), "latency_median_ms": float(np.median(lats)) if lats else None,
                     "latency_max_ms": float(np.max(lats)) if lats else None, "correct": ok, "missed": miss})
        tex.append(f"{label} & {len(ps)} & {lat_s} & {ok}/{len(ps)} & {miss} \\\\")
    tex.append("\\midrule")
    tex.append(f"\\multicolumn{{5}}{{@{{}}l}}{{False alarms: {n_fa} over {normal_h:.2f} h of normal motion}} \\\\")

    res = {"rows": rows, "trials": per, "false_alarms": n_fa, "normal_hours": normal_h,
           "false_alarms_per_hour": n_fa / normal_h if normal_h else None,
           "settings": {"coll_thresh_nm": a.coll_thresh, "t_coll_s": a.t_coll, "window_s": a.window},
           "note": "PHASE is reported as ENC/PHASE: the firmware has no pulse test yet."}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name, pos, neg in (("$r_v$ (encoder faults)", rv_pos, rv_neg), ("$r_m$ (collisions)", rm_pos, rm_neg)):
        if pos and neg:
            fpr, tpr, auc = roc(pos, neg)
            res[f"auc_{name[2:5].strip('_$')}"] = auc
            ax.plot(fpr, tpr, label=f"{name}, AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], ":", color="0.6", lw=0.8)
    ax.set_xlabel("False-positive rate (per 1 s window)")
    ax.set_ylabel("True-positive rate")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out / "hw_roc.pdf")
    (a.out / "hw_results.json").write_text(json.dumps(res, indent=1))
    (a.out / "hw_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex))


if __name__ == "__main__":
    main()
