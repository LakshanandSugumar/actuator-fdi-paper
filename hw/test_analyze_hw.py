"""Self-test for analyze_hw.py on synthetic logs with known answers (no hardware data involved).

    python -m pytest -q hw/test_analyze_hw.py
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FIELDS = ("host_t", "joint_t_us", "pos", "vel", "iq", "iq_ref", "id", "vbus", "tau_ext",
          "residual_v", "mode", "faults", "temp_c", "cmd_pos", "cmd_vel", "cmd_torque")
ENC_MODEL, COLLISION = 1 << 5, 1 << 7


def write_log(path, T=3.0, fs=1000, t_inj=None, kind=None, lat=0.005, rng=None):
    n = int(T * fs)
    t = np.arange(n) / fs
    rv = 0.2 * rng.standard_normal(n)
    tau = 0.01 * rng.standard_normal(n)
    faults = np.zeros(n, dtype=int)
    if kind is not None:
        i0, ia = int(t_inj * fs), int((t_inj + lat) * fs)
        if kind == "enc":
            rv[i0:] += 2.0
            faults[ia:] |= ENC_MODEL
        elif kind == "coll":
            tau[i0:i0 + 20] += 0.3            # 20 ms transient
            faults[ia:ia + 25] |= COLLISION
        elif kind == "load":
            tau[i0:] += 0.2                   # persistent
            faults[ia:] |= COLLISION
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for k in range(n):
            w.writerow([t[k], int(t[k] * 1e6), 0, 0, 0, 0, 0, 24, tau[k], rv[k], 1, faults[k], 30, 0, 0, 0])


def test_known_answers(tmp_path):
    rng = np.random.default_rng(0)
    rows = [("normal1.csv", "none", ""), ("normal2.csv", "none", "")]
    for i in range(2):
        write_log(tmp_path / f"normal{i+1}.csv", T=20, rng=rng)
    specs = [("freeze.csv", "enc_freeze", "enc", 0.004), ("coll.csv", "coll_fast", "coll", 0.003),
             ("load.csv", "payload", "load", 0.006), ("miss.csv", "magnet_shift", None, 0)]
    for fn, fault, kind, lat in specs:
        write_log(tmp_path / fn, t_inj=1.0, kind=kind, lat=lat, rng=rng)
        rows.append((fn, fault, "1.0"))
    with open(tmp_path / "trials.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "fault", "t_inject_s", "notes"])
        w.writerows([r + ("",) for r in rows])
    out = tmp_path / "res"
    subprocess.run([sys.executable, str(HERE / "analyze_hw.py"), str(tmp_path), "--out", str(out)], check=True)
    res = json.loads((out / "hw_results.json").read_text())
    by = {p["file"]: p for p in res["trials"]}
    assert by["freeze.csv"]["class"] == "ENC/PHASE" and abs(by["freeze.csv"]["latency_ms"] - 4) < 1.01
    assert by["coll.csv"]["class"] == "COLL" and abs(by["coll.csv"]["latency_ms"] - 3) < 1.01
    assert by["load.csv"]["class"] == "LOAD"
    assert by["miss.csv"]["class"] is None
    assert res["false_alarms"] == 0 and abs(res["normal_hours"] - 2 * 19.999 / 3600) < 1e-4
    assert res["auc_v"] > 0.9
    assert (out / "hw_roc.pdf").exists() and "Payload step & 1" in (out / "hw_table.tex").read_text()
