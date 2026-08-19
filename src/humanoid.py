"""Humanoid duty + quasi-static dynamics for the Unitree G1.

The three factory actions are executed as standing manipulation (the "for
now" scope excludes locomotion): the legs are a support chain with crouch and
weight-shift cycles, the waist slews the torso, the arms carry the payload
two-handed. Torques are quasi-static gravity chains plus inertial terms —
the same modeling altitude as the FANUC's planar chain, documented with the
same caveat (no full multibody dynamics; the failure laws consume cubic-mean
torque and mean speed, which this captures).

Pose scalars per cycle frame drive both the physics and the UI skeleton:
  crouch  0..1   (0 = tall stand, 1 = deep squat)
  lift    rad    (shoulder pitch away from hanging)
  waist   rad    (torso yaw)
  sway    -1..1  (weight shift right/left)

Everything is linear in payload mass by construction:
  tau_j(t) = tau_base_j(t) + m_payload * tau_perkg_j(t)

Mass bookkeeping (URDF): above-knee mass = total - 2*(ankle links + half
shin); above-hip = torso group + arms; arm chain masses per side.
"""
from __future__ import annotations

import numpy as np

G = 9.80665
N_GRID = 240


def _smooth_cycle(t01: np.ndarray, lo: float, hi: float, hold_frac: float = 0.25):
    """lo -> hi -> lo over one cycle with smooth cosine ramps and a hold."""
    x = np.asarray(t01)
    up_end = 0.5 - hold_frac / 2
    dn_start = 0.5 + hold_frac / 2
    y = np.empty_like(x)
    for i, xi in enumerate(x):
        if xi < up_end:
            y[i] = lo + (hi - lo) * 0.5 * (1 - np.cos(np.pi * xi / up_end))
        elif xi < dn_start:
            y[i] = hi
        else:
            y[i] = lo + (hi - lo) * 0.5 * (1 - np.cos(np.pi * (1 - xi) / (1 - dn_start)))
    return y


# Motion profiles per action: pose-scalar ranges chosen to represent the same
# factory tasks as the arm robots (cadence comes from actions.yaml).
# The three tasks are choreographed to be visibly and mechanically distinct:
#   carton    — mid crouch to conveyor height, mid lift, moderate turn
#   belt      — almost no crouch, big fast waist twist between two belts
#   palletize — deep floor squat, high place lift, slow heavy turn
PROFILES = {
    "carton_pick_place": dict(crouch=(0.15, 0.50), lift=(0.30, 1.00), waist=0.40,
                              hold=0.20, load_frac=(0.28, 0.72)),
    "belt_transfer":     dict(crouch=(0.06, 0.14), lift=(0.60, 0.80), waist=1.15,
                              hold=0.30, load_frac=(0.22, 0.70)),
    "palletize_heavy":   dict(crouch=(0.10, 0.92), lift=(0.25, 1.25), waist=0.50,
                              hold=0.25, load_frac=(0.30, 0.75)),
}


def build_cycle(robot: dict, action_key: str, cycles_per_min: float):
    p = PROFILES[action_key]
    cycle_s = 60.0 / cycles_per_min
    t = np.linspace(0.0, cycle_s, N_GRID, endpoint=False)
    x = t / cycle_s
    crouch = _smooth_cycle(x, *p["crouch"], hold_frac=p["hold"])
    lift = _smooth_cycle(x, *p["lift"], hold_frac=p["hold"])
    waist = p["waist"] * np.sin(2 * np.pi * x)
    sway = np.sin(2 * np.pi * x * 2.0) * 0.6          # two weight shifts per cycle
    loaded = (x >= p["load_frac"][0]) & (x < p["load_frac"][1])

    dt = cycle_s / N_GRID
    d = lambda a: np.gradient(a, dt)
    pose = dict(crouch=crouch, lift=lift, waist=waist, sway=sway,
                d_crouch=d(crouch), d_lift=d(lift), d_waist=d(waist), d_sway=d(sway))
    return dict(t=t, cycle_s=cycle_s, loaded=loaded, pose=pose)


def cycle_torques(robot: dict, cyc: dict):
    """Returns tau_base [n,J], tau_perkg [n,J], omega [n,J] for all 23 joints."""
    P = cyc["pose"]
    n = len(cyc["t"])
    joints = robot["joints"]
    J = len(joints)
    jx = {j: i for i, j in enumerate(joints)}
    g = robot["geom"]; m = robot["masses_g1"]
    loaded = cyc["loaded"].astype(float)

    crouch, lift, waist, sway = P["crouch"], P["lift"], P["waist"], P["sway"]
    tau_b = np.zeros((n, J)); tau_k = np.zeros((n, J)); omega = np.zeros((n, J))

    M_total = m["total"]
    M_above_knee = M_total - 2 * m["below_knee"]
    M_above_hip = m["torso"] + 2 * m["arm"]

    for side, sgn in (("left", +1.0), ("right", -1.0)):
        # weight fraction on this leg: 0.5 +- 0.3*sway (sway>0 shifts left)
        f = 0.5 + 0.30 * sgn * sway
        F_knee = M_above_knee * f * G
        F_hip = (M_above_hip + 2 * m["thigh"]) * f * G

        # knee: COM moment arm grows with crouch (knee flexion 0.15..1.75 rad)
        d_knee = 0.05 + 0.18 * crouch
        i = jx[f"{side}_knee"]
        tau_b[:, i] = F_knee * d_knee
        tau_k[:, i] = f * G * d_knee * loaded
        omega[:, i] = 1.6 * P["d_crouch"]

        # hip pitch: torso lean + crouch; carrying adds forward lean
        d_hip = 0.04 + 0.14 * crouch + 0.05 * loaded
        i = jx[f"{side}_hip_pitch"]
        tau_b[:, i] = F_hip * d_hip
        tau_k[:, i] = f * G * (d_hip + 0.06) * loaded   # payload sits forward of hip
        omega[:, i] = 1.1 * P["d_crouch"]

        # ankle pitch: balance, small arm + CoP oscillation
        phase = 0.0 if sgn > 0 else np.pi   # mirror the CoP oscillation so the task is side-symmetric
        d_ank = 0.03 + 0.05 * crouch + 0.02 * np.sin(4 * np.pi * np.linspace(0, 1, n) + phase)
        i = jx[f"{side}_ankle_pitch"]
        tau_b[:, i] = F_knee * d_ank
        tau_k[:, i] = f * G * d_ank * loaded
        omega[:, i] = 0.8 * P["d_crouch"]

        # hip roll: stance moment during weight shift
        i = jx[f"{side}_hip_roll"]
        tau_b[:, i] = (M_above_hip * G) * (g["hip_width"] / 2) * np.clip(sgn * sway, 0, 1)
        tau_k[:, i] = G * (g["hip_width"] / 2) * np.clip(sgn * sway, 0, 1) * loaded
        omega[:, i] = 0.5 * np.abs(P["d_sway"])

        # hip yaw / ankle roll: stabilisation floor (fraction of limit)
        for jn, fr in ((f"{side}_hip_yaw", 0.04), (f"{side}_ankle_roll", 0.06)):
            i = jx[jn]
            act_lim = robot["act"][jn]["peak_torque"]
            tau_b[:, i] = fr * act_lim * (0.5 + 0.5 * np.abs(sway))
            omega[:, i] = 0.3 * np.abs(P["d_sway"])

        # ---- arm chain (payload split across both hands) ----
        L_ua, L_fh = g["upper_arm"], g["forearm_hand"]
        r_hand = L_ua * np.sin(lift) + L_fh * np.sin(0.8 * lift) + 0.08
        r_acom = 0.5 * L_ua * np.sin(lift) + 0.3 * L_fh * np.sin(0.8 * lift)
        i = jx[f"{side}_shoulder_pitch"]
        tau_b[:, i] = G * m["arm"] * r_acom
        tau_k[:, i] = G * 0.5 * r_hand * loaded          # half payload per hand
        omega[:, i] = P["d_lift"]

        i = jx[f"{side}_shoulder_roll"]                   # box width reaction
        tau_b[:, i] = 0.4 * G * m["arm"] * r_acom
        tau_k[:, i] = 0.4 * G * 0.5 * r_hand * loaded
        omega[:, i] = 0.5 * np.abs(P["d_lift"])

        i = jx[f"{side}_shoulder_yaw"]
        tau_b[:, i] = 0.15 * G * m["arm"] * r_acom
        tau_k[:, i] = 0.15 * G * 0.5 * r_hand * loaded
        omega[:, i] = 0.4 * np.abs(P["d_waist"])

        r_elb = 0.5 * L_fh * np.sin(0.8 * lift) + 0.08
        i = jx[f"{side}_elbow"]
        tau_b[:, i] = G * (m["forearm_hand"]) * (0.5 * r_elb + 0.02)
        tau_k[:, i] = G * 0.5 * r_elb * loaded
        omega[:, i] = 0.8 * np.abs(P["d_lift"])

        i = jx[f"{side}_wrist_roll"]
        tau_b[:, i] = 0.3 + 0.2 * loaded                  # grip/hold torque, N m
        tau_k[:, i] = 0.06 * loaded                       # box tilt reaction per kg
        omega[:, i] = 0.3 * np.abs(P["d_lift"])

    # waist yaw: torso+arms+payload inertia + posture hold
    i = jx["waist_yaw"]
    I_torso = (m["torso"] * 0.02 + 2 * m["arm"] * 0.25 ** 2)
    r_pay = 0.30
    alpha_w = np.gradient(P["d_waist"], cyc["cycle_s"] / n)
    tau_b[:, i] = I_torso * alpha_w + 3.0 * np.sign(P["d_waist"])
    tau_k[:, i] = (r_pay ** 2) * alpha_w * loaded
    omega[:, i] = P["d_waist"]

    return tau_b, tau_k, omega
