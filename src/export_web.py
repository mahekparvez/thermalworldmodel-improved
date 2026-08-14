"""Export everything the web console needs into web/data.json.

The UI re-implements the same closed-form physics in JS (torque traces are
payload-linear, so the exported (tau_base, tau_perkg) coefficient traces let
the browser recompute exact torques, powers, temperatures, lives and damage
for ANY payload/ambient/time without a server). The trained surrogate is
exported alongside with its held-out metrics for the MODEL tab.

Run: PYTHONPATH=src python src/export_web.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import dynamics
import robots
import worldmodel
from provenance import PARAMS_DIR, load

OUT = os.path.join(os.path.dirname(PARAMS_DIR), "web", "data.json")
SUB = 4  # subsample cycle grid 240 -> 60 points


def export_robot_action(robot, action_key):
    cyc = worldmodel._cycle(robot, action_key)
    tb, tk, angles = dynamics.cycle_torques(robot, cyc)
    fric = dynamics.friction_torque(robot, cyc)
    s = slice(0, None, SUB)
    return {
        "cycle_s": cyc["cycle_s"],
        "t": np.round(cyc["t"][s], 3).tolist(),
        "loaded": cyc["loaded"][s].astype(int).tolist(),
        "tau_base": np.round(tb[s] + fric[s], 4).tolist(),
        "tau_perkg": np.round(tk[s], 5).tolist(),
        "omega": np.round(cyc["omega"][s], 4).tolist(),
        "theta": np.round(cyc["theta"][s], 4).tolist(),
        "a2": np.round(angles["a2"][s], 4).tolist(),
        "a3": np.round(angles["a3"][s], 4).tolist(),
        "a5": np.round(angles["a5"][s], 4).tolist(),
    }


def export_act(act):
    keep = ["kind", "rated_torque", "peak_torque", "kt_out", "R_ohm", "I_noload",
            "gear_eff", "gear_ratio", "eta_gear", "eta_motor", "w_max",
            "C_w", "C_c", "R_wc", "R_ca", "T_warn", "T_crit"]
    d = {k: act[k] for k in keep if k in act}
    d["fail"] = {k: v for k, v in act["fail"].items() if v is not None}
    return d


def main():
    actions_raw = load("actions.yaml")
    action_meta = {k: {"label": actions_raw[k]["label"],
                       "cpm": float(actions_raw[k]["cycles_per_min"]),
                       "ref_payload": actions_raw[k]["reference_payload_kg"]}
                   for k in ("carton_pick_place", "belt_transfer", "palletize_heavy")}
    data = {"actions": action_meta, "robots": {}}
    for rk in ("so101", "fanuc_m10id12"):
        robot = robots.build(rk)
        r = {
            "name": robot["name"], "joints": robot["joints"],
            "lift_joints": robot["lift_joints"], "yaw_joint": robot["yaw_joint"],
            "grip_joint": robot["grip_joint"],
            "geom": robot["geom"], "nominal_pose": robot["nominal_pose"],
            "payload_mode": robot["payload_mode"], "payload_ref": robot["payload_ref"],
            "payload_rated": robot["payload_rated"],
            "overhead_W": worldmodel.get_overhead(robot),
            "act": {j: export_act(robot["act"][j]) for j in robot["joints"]},
            "duty": {ak: export_robot_action(robot, ak) for ak in action_meta},
        }
        data["robots"][rk] = r

    data["anchors"] = {
        "femto": json.load(open(os.path.join(PARAMS_DIR, "anchors", "femto_pronostia.json"))),
        "calibration": json.load(open(os.path.join(PARAMS_DIR, "generated", "calibration.json"))),
        "paderborn": {
            "summary": "Measured-data thermal anchor: 4-node LPTN identified on 185 h of Paderborn PMSM test-bench measurements in the previous stage of this repo; held-out validation 3.19 K MAE (LPTN) / 3.11 K (TNN), free-running 1 h.",
            "R_winding_yoke_K_per_W": 0.045,
            "files": "params/anchors/paderborn/",
        },
    }
    sur = json.load(open(os.path.join(PARAMS_DIR, "generated", "surrogate.json")))
    data["surrogate"] = sur
    with open(OUT, "w") as f:
        json.dump(data, f)
    print(f"wrote {OUT} ({os.path.getsize(OUT)//1024} KB)")


if __name__ == "__main__":
    main()
