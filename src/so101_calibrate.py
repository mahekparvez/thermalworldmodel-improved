"""Calibrate the SO-101 thermal model against YOUR arm — free, ~40 minutes.

The SO-101 thermal parameters are the weakest (ESTIMATED) numbers in
params/robots/so101.yaml. Every STS3215 servo reports its own temperature,
current, and load over the serial bus, so the honest fix costs nothing:

  1. Run this script with the arm connected and lerobot installed
     (pip install lerobot). It commands a safe static hold pose, then logs
     Present_Temperature / Present_Current / Present_Load for every servo at
     1 Hz to a CSV — a heating curve per joint.
  2. Re-run with --fit <csv>: fits R_case_ambient and case_C per servo from
     the exponential heating curve (the case node is what the sensor sees),
     prints a params patch, and reports the fit residual.
  3. Paste the printed values into params/robots/so101.yaml (they become
     source: MEASURED) and re-run tests + train_surrogate.py.

This replaces the two dominant ESTIMATED thermal parameters with
measurements from the actual unit — the same identification discipline the
Paderborn anchor went through, at desk scale.

Usage:
    python src/so101_calibrate.py --log /dev/ttyACM0 --minutes 40
    python src/so101_calibrate.py --fit so101_thermal_log.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def log_telemetry(port: str, minutes: float, out_csv: str):
    try:
        from lerobot.motors.feetech import FeetechMotorsBus
        from lerobot.motors import Motor, MotorNormMode
    except ImportError:
        sys.exit("lerobot not installed — run: pip install lerobot  (needs the physical arm)")
    motors = {name: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100)
              for i, name in enumerate(JOINTS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect()
    print(f"connected on {port}; logging {minutes} min at 1 Hz to {out_csv}")
    print("hold pose: keep the arm in its shipping/rest pose but powered — "
          "torque enabled so the shoulder works against gravity.")
    bus.enable_torque()
    t0 = time.time()
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s"] + [f"{j}_{q}" for j in JOINTS for q in ("temp_C", "current_A", "load_pct")])
        while time.time() - t0 < minutes * 60:
            row = [round(time.time() - t0, 1)]
            for j in JOINTS:
                temp = bus.read("Present_Temperature", j)
                cur = bus.read("Present_Current", j) * 6.5e-3   # 6.5 mA/LSB per Feetech scale
                load = bus.read("Present_Load", j) / 10.0
                row += [temp, round(cur, 3), load]
            w.writerow(row)
            f.flush()
            time.sleep(1.0)
    print("done — now: python src/so101_calibrate.py --fit", out_csv)


def fit(csv_path: str):
    rows = list(csv.reader(open(csv_path)))
    hdr, data = rows[0], np.array(rows[1:], dtype=float)
    t = data[:, 0]
    print("joint            C_case[J/K]  R_ca[K/W]   tau[s]   resid[K]")
    for ji, j in enumerate(JOINTS):
        T = data[:, 1 + ji * 3]
        I = data[:, 2 + ji * 3]
        P = np.mean(I) ** 2 * 4.44          # copper watts through the case
        T0, Tinf_guess = T[0], np.max(T) + 1.0
        # fit T(t) = Tinf - (Tinf - T0) exp(-t/tau) by grid over (Tinf, tau)
        best = (1e9, None, None)
        for Tinf in np.linspace(T0 + 2, T0 + 60, 120):
            for tau in np.geomspace(60, 6000, 120):
                pred = Tinf - (Tinf - T0) * np.exp(-t / tau)
                r = float(np.sqrt(np.mean((pred - T) ** 2)))
                if r < best[0]:
                    best = (r, Tinf, tau)
        r, Tinf, tau = best
        if P < 0.05:
            print(f"{j:15s}  (idle — insufficient self-heating to identify; skip)")
            continue
        R_ca = (Tinf - T[0]) / P
        C_c = tau / R_ca
        print(f"{j:15s}  {C_c:10.1f}  {R_ca:8.2f}  {tau:7.0f}  {r:7.2f}")
    print("\nPaste per-servo values into params/robots/so101.yaml thermal: "
          "section with source: MEASURED, then re-run tests and training.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", metavar="PORT")
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--fit", metavar="CSV")
    ap.add_argument("--out", default="so101_thermal_log.csv")
    a = ap.parse_args()
    if a.log:
        log_telemetry(a.log, a.minutes, a.out)
    elif a.fit:
        fit(a.fit)
    else:
        ap.print_help()
