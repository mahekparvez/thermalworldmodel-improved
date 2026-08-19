"""Export everything the web console needs into web/data.json.

The UI re-implements the closed-form physics in JS: torque traces are
payload-linear, so exported (tau_base, tau_perkg) coefficient traces let the
browser recompute exact torques, powers, temperatures, lives and damage for
ANY payload/ambient/time with no server. Humanoid duties additionally export
the pose scalars (crouch/lift/waist/sway) that drive the skeleton drawing.

Run: PYTHONPATH=src python src/export_web.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import robots
import worldmodel
from provenance import PARAMS_DIR, load

OUT = os.path.join(os.path.dirname(PARAMS_DIR), "web", "data.json")
SUB = 4  # subsample cycle grid 240 -> 60 points


def export_duty(robot, action_key):
    cyc = worldmodel._cycle(robot, action_key)
    tb, tk = worldmodel._torques(robot, cyc)
    s = slice(0, None, SUB)
    d = {
        "cycle_s": cyc["cycle_s"],
        "t": np.round(cyc["t"][s], 3).tolist(),
        "loaded": np.asarray(cyc["loaded"])[s].astype(int).tolist(),
        "tau_base": np.round(tb[s], 4).tolist(),
        "tau_perkg": np.round(tk[s], 5).tolist(),
        "omega": np.round(cyc["omega"][s], 4).tolist(),
    }
    if robot.get("kind") == "humanoid":
        P = cyc["pose"]
        d["pose"] = {k: np.round(P[k][s], 4).tolist() for k in ("crouch", "lift", "waist", "sway")}
    else:
        import dynamics
        _, _, angles = dynamics.cycle_torques(robot, cyc)
        d["theta"] = np.round(cyc["theta"][s], 4).tolist()
        for k in ("a2", "a3", "a5"):
            d[k] = np.round(angles[k][s], 4).tolist()
    return d


def export_act(act):
    keep = ["kind", "rated_torque", "peak_torque", "kt_out", "R_ohm", "I_noload",
            "gear_eff", "gear_ratio", "eta_gear", "eta_motor", "w_max",
            "copper_coeff", "drive_eff",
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
    for rk in ("unitree_g1", "agibot_x2", "fanuc_m10id12"):
        robot = robots.build(rk)
        r = {
            "name": robot["name"], "kind": robot.get("kind", "arm"),
            "joints": robot["joints"],
            "groups": robot.get("groups"),
            "geom": robot["geom"],
            "payload_mode": robot["payload_mode"], "payload_ref": robot["payload_ref"],
            "payload_rated": robot["payload_rated"],
            "overhead_W": worldmodel.get_overhead(robot),
            "cal": worldmodel.get_hum_cal(rk) if robot.get("kind") == "humanoid" else 1.0,
            "act": {j: export_act(robot["act"][j]) for j in robot["joints"]},
            "duty": {ak: export_duty(robot, ak) for ak in action_meta},
        }
        if robot.get("kind") != "humanoid":
            r["nominal_pose"] = robot["nominal_pose"]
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
    data["surrogate"] = json.load(open(os.path.join(PARAMS_DIR, "generated", "surrogate.json")))
    with open(OUT, "w") as f:
        json.dump(data, f)
    print(f"wrote {OUT} ({os.path.getsize(OUT)//1024} KB)")


if __name__ == "__main__":
    main()
