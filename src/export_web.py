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

GEN = os.path.join(PARAMS_DIR, "generated")


def humanoid_motor_layout(rk: str):
    """Per-joint (segment, fraction-along-segment) from the URDF FK files —
    where each motor module physically sits on the limb. G1: own URDF.
    X2: legs from AgiBot's open-source X1 URDF; arms G1-proxy (no X1 arms)."""
    g1 = json.load(open(os.path.join(GEN, "g1_joint_fk.json")))
    x1 = json.load(open(os.path.join(GEN, "x1_joint_fk.json")))

    def leg_fracs(fk, hip, knee, ankle):
        z0, zk, za = fk[hip][2], fk[knee][2], fk[ankle][2]
        thigh, shin = z0 - zk, zk - za
        def f(j, seg):
            z = fk[j][2]
            return round((z0 - z) / thigh, 3) if seg == "thigh" else round((zk - z) / shin, 3)
        return f

    lay = {}
    src = g1 if rk == "unitree_g1" else x1
    knee_key = "left_knee" if rk == "unitree_g1" else "left_knee_pitch"
    for side in ("left", "right"):
        sk = knee_key.replace("left", side)
        f = leg_fracs(src, f"{side}_hip_pitch", sk, f"{side}_ankle_pitch")
        lay[f"{side}_hip_pitch"] = dict(seg="thigh", frac=0.0)
        lay[f"{side}_hip_roll"] = dict(seg="thigh", frac=f(f"{side}_hip_roll", "thigh"))
        lay[f"{side}_hip_yaw"] = dict(seg="thigh", frac=f(f"{side}_hip_yaw", "thigh"))
        lay[f"{side}_knee"] = dict(seg="thigh", frac=1.0)
        if rk == "unitree_g1":
            # per Unitree's official anatomy diagram the two ankle actuators
            # are mounted on the CALF and drive the ankle through connecting
            # rods; the URDF joint axis (what the FK gives) is at the foot
            lay[f"{side}_ankle_pitch"] = dict(seg="shin", frac=0.52, rod=1)
            lay[f"{side}_ankle_roll"] = dict(seg="shin", frac=0.68, rod=1)
        else:
            lay[f"{side}_ankle_pitch"] = dict(seg="shin", frac=1.0)
            lay[f"{side}_ankle_roll"] = dict(seg="shin", frac=1.0, off=0.02)
        # arms: G1 URDF for both (X1 has no arms; X2 tagged proxy)
        z_sp, z_sr = g1[f"{side}_shoulder_pitch"][2], g1[f"{side}_shoulder_roll"][2]
        z_sy, z_el = g1[f"{side}_shoulder_yaw"][2], g1[f"{side}_elbow"][2]
        ua = z_sp - z_el
        lay[f"{side}_shoulder_pitch"] = dict(seg="upperarm", frac=0.0)
        lay[f"{side}_shoulder_roll"] = dict(seg="upperarm", frac=round((z_sp - z_sr) / ua, 3))
        lay[f"{side}_shoulder_yaw"] = dict(seg="upperarm", frac=round((z_sp - z_sy) / ua, 3))
        lay[f"{side}_elbow"] = dict(seg="upperarm", frac=1.0)
        if rk == "unitree_g1":
            # fracs measured from the menagerie 29-DOF model's joint anchors
            # (xanchor at the stand keyframe) along elbow -> wrist_yaw
            lay[f"{side}_wrist_roll"] = dict(seg="forearm", frac=0.545)
            lay[f"{side}_wrist_pitch"] = dict(seg="forearm", frac=0.751)
            lay[f"{side}_wrist_yaw"] = dict(seg="forearm", frac=1.0)
        else:
            lay[f"{side}_wrist_roll"] = dict(seg="forearm", frac=0.45)
    lay["waist_yaw"] = dict(seg="torso", frac=0.0)
    if rk == "unitree_g1":
        # waist roll/pitch actuators sit 4.4 cm above the yaw stage
        # (menagerie xanchor: 18.6% up the pelvis->chest segment)
        lay["waist_roll"] = dict(seg="torso", frac=0.186)
        lay["waist_pitch"] = dict(seg="torso", frac=0.186, off=0.03)
    return lay


def motor_meta(rk: str, robot, jn: str, lay):
    act = robot["act"][jn]
    grp = (robot.get("groups") or {}).get(jn, jn)
    if rk == "unitree_g1":
        typ = f"Unitree QDD planetary module — {grp.replace('_',' ')} class, {act['peak_torque']:.0f} N·m / {act['w_max']:.0f} rad/s (official URDF)"
    elif rk == "agibot_x2":
        src = "X1 URDF proxy" if any(k in jn for k in ("hip", "knee", "ankle", "waist")) else "ESTIMATED class"
        typ = f"AgiBot PowerFlow-family QDD — {grp.replace('_',' ')} class, {act['peak_torque']:.0f} N·m ({src})"
    else:
        red = "RV cycloidal" if act.get("reducer") == "rv" else "wrist precision (strain-wave class)"
        typ = f"FANUC αi-series AC servo + {red} reducer — rated {act['rated_torque']:.0f} N·m (est. within datasheet anchors)"
    if lay and jn in lay:
        l = lay[jn]
        pct = int(round(l["frac"] * 100))
        seg = {"thigh": "thigh", "shin": "shin", "upperarm": "upper arm", "forearm": "forearm", "torso": "torso"}[l["seg"]]
        side = "left " if jn.startswith("left") else "right " if jn.startswith("right") else ""
        loc = f"{side}{seg}, {pct}% along from the joint above" if 0 < l["frac"] < 1 else               (f"at the top of the {side}{seg}" if l["frac"] == 0 else f"at the end of the {side}{seg}")
    else:
        loc = {"J1": "inside the base casting", "J2": "at the shoulder axis",
               "J3": "at the elbow casting",
               "J4": "forearm root, 0.20 m past the elbow (URDF)",
               "J5": "at the wrist", "J6": "at the tool flange"}.get(jn, "")
    return {"type": typ, "loc": loc}


def export_duty(robot, action_key):
    cyc = worldmodel._cycle(robot, action_key)
    tb, tk = worldmodel._torques(robot, cyc, action_key)
    s = slice(0, None, SUB)
    mjp = os.path.join(PARAMS_DIR, "generated", "mj_duty", f"{robot['key']}__{action_key}.json")
    mj = json.load(open(mjp)) if os.path.exists(mjp) else None
    d = {
        "engine": (mj or {}).get("engine"), "engine_source": (mj or {}).get("source"),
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
        lay = humanoid_motor_layout(rk) if robot.get("kind") == "humanoid" else None
        r = {
            "name": robot["name"], "kind": robot.get("kind", "arm"),
            "joints": robot["joints"],
            "layout": lay,
            "motors": {j: motor_meta(rk, robot, j, lay) for j in robot["joints"]},
            "power": robot["power"],
            "groups": robot.get("groups"),
            "geom": robot["geom"],
            "payload_mode": robot["payload_mode"], "payload_ref": robot["payload_ref"],
            "payload_rated": robot["payload_rated"],
            "overhead_W": worldmodel.get_overhead(robot),
            "cal": worldmodel.get_hum_cal(rk) if robot.get("kind") == "humanoid" else 1.0,
            "act": {j: export_act(robot["act"][j]) for j in robot["joints"]},
            "duty": {ak: export_duty(robot, ak) for ak in action_meta},
            # per-frame world positions of every joint + body markers,
            # replayed from the SAME MuJoCo trajectory the torques came from
            "skel": {ak: json.load(open(os.path.join(
                PARAMS_DIR, "generated", "mj_skel", f"{rk}__{ak}.json")))
                for ak in action_meta},
            # the MJCF itself + live-mode metadata: the console runs MuJoCo
            # (official @mujoco/mujoco WASM, same 3.11 engine) in the browser
            # and drives this model through the same choreography
            "mjcf": open(os.path.join(PARAMS_DIR, "generated", {
                "unitree_g1": "g1_primitive.xml",
                "agibot_x2": "x2_authored.xml",
                "fanuc_m10id12": "fanuc_authored.xml"}[rk])).read(),
            "live": ({
                "jsuffix": "_joint" if rk == "unitree_g1" else "",
                "free": True,
                "hand_bodies": (["left_wrist_yaw_link", "right_wrist_yaw_link"]
                                if rk == "unitree_g1"
                                else ["left_forearm_hand", "right_forearm_hand"]),
                "foot_bodies": (["left_ankle_roll_link", "right_ankle_roll_link"]
                                if rk == "unitree_g1"
                                else ["left_foot", "right_foot"]),
                "pelvis_body": "pelvis",
                "torso_body": "torso_link" if rk == "unitree_g1" else "torso",
                "head_h": 0.35 if rk == "unitree_g1" else 0.32,
            } if robot.get("kind") == "humanoid" else {
                "jsuffix": "", "free": False, "tool_body": "tool",
                "base_h": robot["geom"]["base_h"],
                "q_sign": [1, -1, -1, 1, -1, 1],
            }),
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
