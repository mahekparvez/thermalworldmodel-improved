"""Inverse dynamics over a duty cycle — planar-lumped, payload-linear.

The lift joints (sagittal plane) carry gravity + inertia; the yaw joint
carries configuration-dependent inertia; roll/grip joints carry small inertia
and optional gripper clamping torque. Everything is linear in payload
mass by construction:

    tau_j(t) = tau_base_j(t) + m_payload * tau_perkg_j(t)   [+ friction(omega)]

so the UI can slide payload exactly, with no re-simulation. Friction does not
depend on payload and is added separately (sign(omega) term).

This is deliberately not a full 6-DOF RNEA: FANUC does not publish the link
inertia tensors a faithful RNEA would need, and the failure laws consume
cubic-mean torque and mean speed, which the planar model captures. The
simplification and its direction of error are stated in REPORT.md.
"""
from __future__ import annotations

import numpy as np

G = 9.80665


def cycle_torques(robot: dict, cyc: dict):
    """Returns tau_base [n,J], tau_perkg [n,J], plus absolute joint angles for the UI."""
    joints = cyc["joints"]
    n = len(cyc["t"])
    J = len(joints)
    jx = {j: i for i, j in enumerate(joints)}
    g = robot["geom"]; ms = robot["masses"]; nom = robot["nominal_pose"]
    lift = robot["lift_joints"]
    th = cyc["theta"]; al = cyc["alpha"]

    # absolute link angles from horizontal (sagittal plane)
    a2 = nom["a2"] + th[:, jx[lift[0]]]
    a3 = a2 + nom["rel3"] + th[:, jx[lift[1]]]
    a5 = a3 + nom["rel5"] + th[:, jx[lift[2]]]
    L2, L3, L5, Lg = g["L2"], g["L3"], g["L5"], g["Lg"]

    # horizontal distances from each lift axis to downstream COMs / tip
    # from shoulder (lift0):
    x_e = L2 * np.cos(a2)                       # elbow
    x_w = x_e + L3 * np.cos(a3)                 # wrist joint
    x_t = x_w + (L5 + Lg) * np.cos(a5)          # tip / payload
    com_up = 0.5 * L2 * np.cos(a2)
    com_fo = x_e + 0.5 * L3 * np.cos(a3)
    com_wr = x_w + 0.5 * L5 * np.cos(a5)
    com_hd = x_w + (L5 + 0.5 * Lg) * np.cos(a5)

    tau_base = np.zeros((n, J)); tau_perkg = np.zeros((n, J))

    # --- lift joint 0 (shoulder): all downstream links ---
    i = jx[lift[0]]
    tau_base[:, i] = G * (ms["upper"] * com_up + ms["fore"] * com_fo
                          + ms["wrist"] * com_wr + ms["hand"] * com_hd)
    tau_perkg[:, i] = G * x_t
    # inertia about shoulder (nominal config)
    I0 = (ms["upper"] * (0.5 * L2) ** 2 + ms["fore"] * np.mean(com_fo) ** 2
          + ms["wrist"] * np.mean(com_wr) ** 2 + ms["hand"] * np.mean(com_hd) ** 2)
    tau_base[:, i] += I0 * al[:, i]
    tau_perkg[:, i] += np.mean(x_t) ** 2 * al[:, i]

    # --- lift joint 1 (elbow): forearm onward, arms measured from elbow ---
    i = jx[lift[1]]
    xe_fo = 0.5 * L3 * np.cos(a3)
    xe_wr = L3 * np.cos(a3) + 0.5 * L5 * np.cos(a5)
    xe_hd = L3 * np.cos(a3) + (L5 + 0.5 * Lg) * np.cos(a5)
    xe_t = L3 * np.cos(a3) + (L5 + Lg) * np.cos(a5)
    tau_base[:, i] = G * (ms["fore"] * xe_fo + ms["wrist"] * xe_wr + ms["hand"] * xe_hd)
    tau_perkg[:, i] = G * xe_t
    I1 = ms["fore"] * (0.5 * L3) ** 2 + ms["wrist"] * np.mean(xe_wr) ** 2 + ms["hand"] * np.mean(xe_hd) ** 2
    tau_base[:, i] += I1 * al[:, i]
    tau_perkg[:, i] += np.mean(xe_t) ** 2 * al[:, i]

    # --- lift joint 2 (wrist pitch): wrist + hand + payload ---
    i = jx[lift[2]]
    xw_wr = 0.5 * L5 * np.cos(a5)
    xw_hd = (L5 + 0.5 * Lg) * np.cos(a5)
    xw_t = (L5 + Lg) * np.cos(a5)
    tau_base[:, i] = G * (ms["wrist"] * xw_wr + ms["hand"] * xw_hd)
    tau_perkg[:, i] = G * xw_t
    I2 = ms["wrist"] * (0.5 * L5) ** 2 + ms["hand"] * np.mean(xw_hd) ** 2
    tau_base[:, i] += I2 * al[:, i]
    tau_perkg[:, i] += np.mean(xw_t) ** 2 * al[:, i]

    # --- yaw joint: inertia about vertical axis, configuration-dependent ---
    i = jx[robot["yaw_joint"]]
    Iyaw_base = (ms["upper"] * com_up ** 2 + ms["fore"] * com_fo ** 2
                 + ms["wrist"] * com_wr ** 2 + ms["hand"] * com_hd ** 2)
    tau_base[:, i] = Iyaw_base * al[:, i]
    tau_perkg[:, i] = x_t ** 2 * al[:, i]

    # --- roll joints: small link inertia + payload offset inertia ---
    r_off = 0.05
    for jn in robot["roll_joints"]:
        i = jx[jn]
        I_r = ms["hand"] * (0.3 * Lg) ** 2 + 0.2 * ms["wrist"] * (0.3 * L5) ** 2
        tau_base[:, i] = I_r * al[:, i]
        tau_perkg[:, i] = r_off ** 2 * al[:, i]

    # --- grip joint (if the robot clamps) or tool roll (FANUC J6) ---
    i = jx[robot["grip_joint"]]
    if robot["grip_hold_torque"] > 0:
        tau_base[:, i] += robot["grip_hold_torque"] * cyc["loaded"]
        tau_base[:, i] += (0.15 * robot["grip_hold_torque"]) * (~cyc["loaded"])
    else:
        r_g = 0.04
        I_g = 0.05 * ms["hand"] * r_g ** 2
        tau_base[:, i] += I_g * al[:, i]
        tau_perkg[:, i] += r_g ** 2 * al[:, i]

    # payload torque only applies while carrying
    tau_perkg *= cyc["loaded"][:, None]

    angles = dict(a2=a2, a3=a3, a5=a5)
    return tau_base, tau_perkg, angles


def friction_torque(robot: dict, cyc: dict):
    """Friction torque trace per joint (payload-independent)."""
    joints = cyc["joints"]
    w = cyc["omega"]
    fr = robot["friction"]
    out = np.zeros_like(w)
    for i, j in enumerate(joints):
        out[:, i] = fr["coul"][j] * np.sign(w[:, i]) + fr["visc"][j] * w[:, i]
    return out
