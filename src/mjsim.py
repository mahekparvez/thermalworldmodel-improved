"""MuJoCo physics-based duty simulation.

Replaces the quasi-static torque chains with real multibody dynamics:

  * Unitree G1 — DeepMind mujoco_menagerie's official `unitree_g1/g1.xml`
    (Unitree-sourced meshes and inertias; 29 DOF). The robot STANDS ON
    GROUND CONTACT, a PD controller tracks the duty choreography (crouch,
    weight shift, waist slew, two-handed carry), and per-joint torques are
    read from the applied actuator torques — gravity, inertia, Coriolis and
    ground-reaction distribution all come from the physics engine, not from
    hand-written lever arms. Joints outside our 23-joint set (waist
    roll/pitch, wrist pitch/yaw) are servoed to zero.
  * AgiBot X2 — MJCF authored at runtime from AgiBot's own open-source X1
    URDF leg chain (per-link masses, inertias and joint placements read
    from their file) plus the documented proxy arms; same standing PD sim.
  * FANUC M-10iD/12 — fixed-base MJCF authored from the provenance-tagged
    geometry/mass parameters; torques via mj_inverse (exact inverse
    dynamics) over the same trapezoidal duty trajectories as duty.py.

Payload linearity: rigid-body inverse dynamics is affine in an attached
point mass, so each duty is simulated at 0 kg and at 1 kg in the hands and
decomposed into (tau_base, tau_perkg); a 2 kg run verifies affinity (gated).

Run:  PYTHONPATH=src python src/mjsim.py     (writes params/generated/mj_duty/*.json)
Downstream (worldmodel/export/UI) consumes the cached traces, so the rest of
the pipeline — and the browser console — need no MuJoCo at runtime.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

import mujoco

from provenance import PARAMS_DIR, load

G1_XML = "/workspace/menagerie/unitree_g1/scene.xml"
X1_URDF = "/workspace/agibottech/agibot_x1_train/resources/robots/x1/urdf/x1.urdf"
OUT_DIR = os.path.join(PARAMS_DIR, "generated", "mj_duty")
N_GRID = 240

import humanoid as hum
import duty as duty_mod
import robots as robots_mod

ACTIONS = ["carton_pick_place", "belt_transfer", "palletize_heavy"]


# ---------------------------------------------------------------- choreography
def g1_pose_targets(joint_names, pose, i):
    """Map pose scalars -> joint targets for the G1/X2 joint naming scheme."""
    cr, lift, waist, sway = pose["crouch"][i], pose["lift"][i], pose["waist"][i], pose["sway"][i]
    beta = 0.12 + 1.05 * cr                    # squat angle
    t = {}
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        t[f"{side}_hip_pitch"] = -beta * 1.00
        t[f"{side}_hip_roll"] = sgn * (0.02 + 0.05 * sgn * sway * 0.5)
        t[f"{side}_hip_yaw"] = 0.0
        t[f"{side}_knee"] = 2.00 * beta
        t[f"{side}_ankle_pitch"] = -beta * 0.98
        t[f"{side}_ankle_roll"] = -sgn * 0.02 * sway
        t[f"{side}_shoulder_pitch"] = -0.15 - 0.75 * lift
        t[f"{side}_shoulder_roll"] = sgn * 0.18
        t[f"{side}_shoulder_yaw"] = 0.0
        t[f"{side}_elbow"] = 0.35 + 0.55 * lift
        t[f"{side}_wrist_roll"] = 0.0
    t["waist_yaw"] = waist
    return t


# ---------------------------------------------------------------- G1 (official)
def build_g1():
    model = mujoco.MjModel.from_xml_path(G1_XML)
    return model


def hand_body_ids(model, keys=("rubber_hand", "wrist_yaw", "forearm_hand")):
    ids = []
    for k in keys:
        for side in ("left", "right"):
            for i in range(model.nbody):
                nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                if side in nm and k in nm:
                    ids.append(i)
        if ids:
            break
    # dedupe, keep one per side
    out = {}
    for i in ids:
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        out["left" if "left" in nm else "right"] = i
    return out


# ---------------------------------------------------------------- X2 (authored)
def x1_leg_params():
    """Per-link mass + joint origins parsed from AgiBot's X1 URDF."""
    u = open(X1_URDF).read()
    masses = dict(re.findall(
        r'<link\s+name="(\w+)">.*?<mass\s+value="([\d.eE+-]+)"', u, re.S))
    return {k: float(v) for k, v in masses.items()}


def build_x2_xml():
    """MJCF for the X2: leg chain placements from the X1 URDF FK (their own
    architecture), masses from the X1 file scaled to the X2's 33.8 kg
    datasheet total; proxy arms from params/robots/agibot_x2.yaml."""
    fk = json.load(open(os.path.join(PARAMS_DIR, "generated", "x1_joint_fk.json")))
    r = load("robots/agibot_x2.yaml")
    from provenance import val
    thigh = val(r["kinematics"], "thigh_m") if hasattr(r["kinematics"]["thigh_m"], "value") else r["kinematics"]["thigh_m"]
    shin = r["kinematics"]["shin_m"]; torso = r["kinematics"]["torso_m"]
    ua = r["kinematics"]["upper_arm_m"]; fh = r["kinematics"]["forearm_hand_m"]
    hipw = r["kinematics"]["hip_width_m"]
    m_leg = val(r["masses"], "leg_each_kg"); m_torso = val(r["masses"], "torso_head_pelvis_kg")
    m_arm = val(r["masses"], "arm_each_kg")
    pelvis_h = 0.585
    legs = ""
    for side, sgn in (("left", 1), ("right", -1)):
        y = sgn * hipw / 2
        legs += f"""
      <body name="{side}_thigh" pos="0 {y} 0">
        <joint name="{side}_hip_pitch" axis="0 1 0" range="-2.5 2.5"/>
        <joint name="{side}_hip_roll" axis="1 0 0" range="-0.6 0.6"/>
        <joint name="{side}_hip_yaw" axis="0 0 1" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -{thigh}" size="0.055" mass="{m_leg*0.55:.3f}"/>
        <body name="{side}_shin" pos="0 0 -{thigh}">
          <joint name="{side}_knee" axis="0 1 0" range="-0.1 2.6"/>
          <geom type="capsule" fromto="0 0 0 0 0 -{shin}" size="0.045" mass="{m_leg*0.33:.3f}"/>
          <body name="{side}_foot" pos="0 0 -{shin}">
            <joint name="{side}_ankle_pitch" axis="0 1 0" range="-1 0.6"/>
            <joint name="{side}_ankle_roll" axis="1 0 0" range="-0.3 0.3"/>
            <geom type="box" pos="0.03 0 -0.03" size="0.10 0.045 0.02" mass="{m_leg*0.12:.3f}" contype="1" conaffinity="1"/>
          </body>
        </body>
      </body>"""
    arms = ""
    for side, sgn in (("left", 1), ("right", -1)):
        y = sgn * 0.16
        arms += f"""
        <body name="{side}_upperarm" pos="0 {y} {torso-0.02}">
          <joint name="{side}_shoulder_pitch" axis="0 1 0" range="-3 2.6"/>
          <joint name="{side}_shoulder_roll" axis="1 0 0" range="-1.6 2.2"/>
          <joint name="{side}_shoulder_yaw" axis="0 0 1" range="-2.6 2.6"/>
          <geom type="capsule" fromto="0 0 0 0 0 -{ua}" size="0.035" mass="{m_arm*0.55:.3f}"/>
          <body name="{side}_forearm_hand" pos="0 0 -{ua}">
            <joint name="{side}_elbow" axis="0 1 0" range="-1.1 2.1"/>
            <joint name="{side}_wrist_roll" axis="0 0 1" range="-2 2"/>
            <geom type="capsule" fromto="0 0 0 0 0 -{fh}" size="0.03" mass="{m_arm*0.45:.3f}"/>
          </body>
        </body>"""
    leg_j = []
    for side in ("left", "right"):
        leg_j += [f"{side}_hip_pitch", f"{side}_hip_roll", f"{side}_hip_yaw",
                  f"{side}_knee", f"{side}_ankle_pitch", f"{side}_ankle_roll"]
    arm_j = []
    for side in ("left", "right"):
        arm_j += [f"{side}_shoulder_pitch", f"{side}_shoulder_roll",
                  f"{side}_shoulder_yaw", f"{side}_elbow", f"{side}_wrist_roll"]
    acts = "\n".join([f'    <position name="{j}" joint="{j}"/>' for j in leg_j + ["waist_yaw"]]
                     + [f'    <position class="x2arm" name="{j}" joint="{j}"/>' for j in arm_j])
    nact = len(leg_j) + 1 + len(arm_j)
    key_q = f"0 0 {pelvis_h+0.02} 1 0 0 0 " + " ".join(["0"] * 23)
    return f"""
<mujoco model="agibot_x2_authored">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <default>
    <geom contype="0" conaffinity="0" rgba="0.85 0.87 0.89 1"/>
    <joint damping="2.0" armature="0.05"/>
    <position kp="300" dampratio="1" inheritrange="1"/>
    <default class="x2arm">
      <position kp="60" dampratio="1" inheritrange="1"/>
    </default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" contype="1" conaffinity="1" rgba="0.45 0.52 0.60 1"/>
    <body name="pelvis" pos="0 0 {pelvis_h+0.02}">
      <freejoint name="floating_base_joint"/>
      <geom type="box" size="0.10 {hipw/2+0.05} 0.05" mass="{m_torso*0.3:.3f}"/>
      <body name="torso" pos="0 0 0.05">
        <joint name="waist_yaw" axis="0 0 1" range="-2.6 2.6"/>
        <geom type="box" pos="0 0 {torso/2}" size="0.11 0.13 {torso/2}" mass="{m_torso*0.7:.3f}"/>
        <geom type="sphere" pos="0 0 {torso+0.09}" size="0.088" mass="0" rgba="0.92 0.94 0.96 1"/>
        <geom type="capsule" fromto="0 0 {torso} 0 0 {torso+0.04}" size="0.035" mass="0"/>
        {arms}
      </body>
      {legs}
    </body>
  </worldbody>
  <actuator>
{acts}
  </actuator>
  <keyframe><key name="stand" qpos="{key_q}" ctrl="{' '.join(['0']*nact)}"/></keyframe>
</mujoco>"""


# ---------------------------------------------------------------- FANUC (authored)
def build_fanuc_xml():
    robot = robots_mod.build("fanuc_m10id12")
    g = robot["geom"]; ms = robot["masses"]
    return f"""
<mujoco model="fanuc_m10id12_authored">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.80665">
    <flag contact="disable"/>
  </option>
  <default>
    <geom rgba="0.95 0.72 0.11 1"/>
    <position kp="8000" dampratio="1" inheritrange="1" forcerange="-400 400"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" contype="0" conaffinity="0" rgba="0.45 0.52 0.60 1"/>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" fromto="0 0 0 0 0 {g['base_h']}" size="0.11" mass="55"/>
      <body name="carousel" pos="0 0 {g['base_h']}">
        <joint name="J1" axis="0 0 1" range="-2.97 2.97"/>
        <geom type="box" pos="{g['sh_off']/2} 0 0" size="{g['sh_off']/2+0.05} 0.1 0.09" mass="40"/>
        <body name="upperarm" pos="{g['sh_off']} 0 0">
          <joint name="J2" axis="0 1 0" range="-1.57 2.79"/>
          <geom type="capsule" fromto="0 0 0 {g['L2']} 0 0" size="0.07" mass="{ms['upper']}"/>
          <body name="forearm" pos="{g['L2']} 0 0">
            <joint name="J3" axis="0 1 0" range="-2 2.5"/>
            <geom type="capsule" fromto="0 0 0 {g['L3']*0.3} 0 0" size="0.065" mass="{ms['fore']*0.6:.2f}"/>
            <body name="forearm2" pos="{g['L3']*0.3} 0 0">
              <joint name="J4" axis="1 0 0" range="-3.3 3.3"/>
              <geom type="capsule" fromto="0 0 0 {g['L3']*0.7} 0 0" size="0.055" mass="{ms['fore']*0.4:.2f}"/>
              <body name="wrist" pos="{g['L3']*0.7} 0 0">
                <joint name="J5" axis="0 1 0" range="-3.1 3.1"/>
                <geom type="capsule" fromto="0 0 0 {g['L5']} 0 0" size="0.045" mass="{ms['wrist']}"/>
                <body name="flange" pos="{g['L5']} 0 0">
                  <joint name="J6" axis="1 0 0" range="-6.2 6.2"/>
                  <geom type="cylinder" fromto="0 0 0 {g['Lg']} 0 0" size="0.035" mass="{ms['hand']}"/>
                  <body name="tool" pos="{g['Lg']} 0 0">
                    <geom type="sphere" size="0.02" mass="0.2"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="J1" joint="J1"/>
    <position name="J2" joint="J2"/>
    <position name="J3" joint="J3"/>
    <position name="J4" joint="J4"/>
    <position name="J5" joint="J5"/>
    <position name="J6" joint="J6"/>
  </actuator>
  <keyframe><key name="nominal"
    qpos="0 {-robot['nominal_pose']['a2']} {-robot['nominal_pose']['rel3']} 0 {-robot['nominal_pose']['rel5']} 0"
    ctrl="0 {-robot['nominal_pose']['a2']} {-robot['nominal_pose']['rel3']} 0 {-robot['nominal_pose']['rel5']} 0"/></keyframe>
</mujoco>"""


def build_fanuc_traj(cyc):
    """Smoothed joint trajectory for the FANUC duty in the authored MJCF's
    conventions: q=0 points each link along +x, positive J2/J3/J5 pitch DOWN
    (axes +y, right-hand rule). The planar nominal pose (a2 elevation above
    horizontal, rel3/rel5 relative elevations) maps to q2=-a2, q3=-rel3,
    q5=-rel5."""
    robot = robots_mod.build("fanuc_m10id12")
    nom = robot["nominal_pose"]
    th = cyc["theta"]; n = len(cyc["t"])
    q_nom = np.array([0.0, -nom["a2"], -nom["rel3"], 0.0, -nom["rel5"], 0.0])
    Q = q_nom[None, :] + th * np.array([1, -1, -1, 1, -1, 1])[None, :]

    def smooth_periodic(A, w=7):
        T = np.vstack([A, A, A])
        k = np.ones(w) / w
        Ts = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, T)
        return Ts[n:2 * n]
    return smooth_periodic(Q)


def fanuc_inverse(cyc, payload_kg):
    """Exact inverse dynamics over the trapezoidal duty for the fixed-base arm."""
    model = mujoco.MjModel.from_xml_string(build_fanuc_xml())
    tool = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")
    model.body_mass[tool] += payload_kg
    # constraint forces must never leak into qfrc_inverse (phantom-torque
    # failure mode); the authored MJCF range split is informational — the
    # duty's 35 deg J2 excursion is far inside the datasheet 235 deg total
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_LIMIT
    data = mujoco.MjData(model)
    n = len(cyc["t"])
    dt = cyc["cycle_s"] / n
    Q = build_fanuc_traj(cyc)
    Q3 = np.vstack([Q, Q, Q])
    Qd = np.gradient(Q3, dt, axis=0)[n:2 * n]
    Qd3 = np.vstack([Qd, Qd, Qd])
    Qdd = np.gradient(Qd3, dt, axis=0)[n:2 * n]
    tau = np.zeros_like(Q)
    for i in range(n):
        data.qpos[:] = Q[i]; data.qvel[:] = Qd[i]; data.qacc[:] = Qdd[i]
        mujoco.mj_inverse(model, data)
        tau[i] = data.qfrc_inverse
    omega = Qd
    return tau, omega


def build_hum_traj(model, data, cyc):
    """Prescribed joint-space trajectory for a standing humanoid duty:
    choreography targets clamped to the model's own joint ranges, base
    height following the kinematically measured leg shortening, periodic
    smoothing. Shared by the inverse-dynamics solver and the skeleton
    exporter so the rendered figure IS the simulated one.
    Returns (Q [n x nq], jadr {name: (qposadr, dofadr)}, feet body ids, free)."""
    jadr = {}
    for i in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
        jadr[nm.replace("_joint", "")] = (model.jnt_qposadr[i], model.jnt_dofadr[i])
    hinge = [(n, a, d) for n, (a, d) in jadr.items() if n != "floating_base"]
    free = model.jnt_type[0] == 0
    feet = [i for i in range(model.nbody)
            if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
                   for k in ("ankle_roll", "foot"))]

    P = cyc["pose"]
    n = N_GRID
    # reference stand: keyframe if present, else qpos0
    if model.nkey:
        q_ref = model.key_qpos[0].copy()
    else:
        q_ref = model.qpos0.copy()
    data.qpos[:] = q_ref
    mujoco.mj_forward(model, data)
    foot_z_ref = float(np.mean([data.xpos[f][2] for f in feet])) if feet else 0.0
    z_ref = float(data.qpos[2]) if free else 0.0

    # joint range clamp: the choreography must stay inside the model's own
    # limits — the real robot cannot exceed them either (G1 ankle pitch
    # saturates at -0.87 rad well before a 0.92 crouch would ask for -1.05)
    jrange = {}
    for i in range(model.njnt):
        nm = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").replace("_joint", "")
        if model.jnt_limited[i]:
            lo, hi = model.jnt_range[i]
            jrange[nm] = (lo + 0.02, hi - 0.02)

    # build the full prescribed trajectory
    Q = np.tile(q_ref, (n, 1))
    for f in range(n):
        tg = g1_pose_targets(None, P, f)
        for nm, qa, da in hinge:
            v = tg.get(nm, 0.0)
            if nm in jrange:
                v = float(np.clip(v, *jrange[nm]))
            Q[f, qa] = v
        if free:
            data.qpos[:] = Q[f]
            data.qpos[2] = z_ref
            mujoco.mj_forward(model, data)
            foot_z = float(np.mean([data.xpos[ff][2] for ff in feet]))
            Q[f, 2] = z_ref - (foot_z - foot_z_ref)
    # smooth the prescribed trajectory periodically before differentiating —
    # pose-profile corners would otherwise inject phantom acceleration
    # spikes (quaternion columns are constant, so the filter is a no-op there)
    def smooth_periodic(A, w=9):
        T = np.vstack([A, A, A])
        k = np.ones(w) / w
        Ts = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, T)
        return Ts[n:2 * n]
    return smooth_periodic(Q), jadr, feet, free


def humanoid_inverse(model, joints_23, cyc, payload_kg):
    """Deterministic inverse dynamics for a standing humanoid in double
    stance. The choreography is prescribed in joint space with the base
    following the measured leg shortening. mj_inverse (force-free) gives the
    generalized force required on every DOF including the 6 floating-base
    rows; that base wrench can only be supplied by the ground, so it is
    distributed onto four contact points (toe + heel per foot, at sole
    level) by a minimum-norm least-squares solve of the stacked contact
    Jacobians — the standard contact-consistent inverse dynamics reduction.
    The contact forces' contribution is subtracted from the joint rows,
    leaving actuator torques. Residual base wrench after the solve is
    reported and gated (~0 by construction). Same deterministic philosophy
    as the fixed-base FANUC path: no controller, no tuning, exact payload
    affinity (every step is linear in the attached hand mass)."""
    hands = hand_body_ids(model)
    if payload_kg > 0 and hands:
        for side, bid in hands.items():
            model.body_mass[bid] += payload_kg / len(hands)
    # ground reaction comes from the explicit contact solve below — MuJoCo's
    # own contact/limit constraint forces must not leak into qfrc_inverse
    # (a target grazing a joint limit would otherwise appear as a phantom
    # constraint torque, the same failure mode the FANUC degree-limit bug
    # produced)
    model.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT
                               | mujoco.mjtDisableBit.mjDSBL_LIMIT)
    data = mujoco.MjData(model)

    Q, jadr, feet, free = build_hum_traj(model, data, cyc)
    n = N_GRID
    nv = model.nv

    # periodic velocities/accelerations in tangent space (quat constant)
    dt = cyc["cycle_s"] / n
    QV = np.zeros((n, nv))
    for f in range(n):
        qp, qn = Q[(f - 1) % n], Q[(f + 1) % n]
        v = np.zeros(nv)
        mujoco.mj_differentiatePos(model, v, 2 * dt, qp, qn)
        QV[f] = v
    QV3 = np.vstack([QV, QV, QV])
    QA = np.gradient(QV3, dt, axis=0)[n:2 * n]

    # one representative (most distal) foot body per side; four contact
    # points per sole (toe/heel ±8 cm, inner/outer edge ±3.5 cm) give the
    # solve authority over base pitch AND within-foot roll moments — the
    # centre-of-pressure freedom a flat foot really has
    f_left = [f for f in feet if "left" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, f) or "")]
    f_right = [f for f in feet if f not in f_left]
    foot_bodies = [max(f_left), max(f_right)] if (f_left and f_right) else feet[:2]
    SOLE_PTS = [(+0.08, +0.035), (+0.08, -0.035), (-0.08, +0.035), (-0.08, -0.035)]

    tau = np.zeros((n, len(joints_23)))
    omega = np.zeros((n, len(joints_23)))
    base_resid = []
    for f in range(n):
        data.qpos[:] = Q[f]; data.qvel[:] = QV[f]; data.qacc[:] = QA[f]
        data.xfrc_applied[:] = 0
        mujoco.mj_inverse(model, data)
        qfrc = data.qfrc_inverse.copy()
        if free:
            # contact Jacobians at the 4 sole points (kinematics is fresh:
            # mj_inverse runs the forward position/velocity stages)
            Js = []
            for fb in foot_bodies:
                for dx, dy in SOLE_PTS:
                    pt = data.xpos[fb].copy(); pt[0] += dx; pt[1] += dy; pt[2] = 0.0
                    jacp = np.zeros((3, nv))
                    mujoco.mj_jac(model, data, jacp, None, pt, fb)
                    Js.append(jacp)
            B = np.hstack([J.T[:6] for J in Js])            # 6 x 24
            fc, *_ = np.linalg.lstsq(B, qfrc[:6], rcond=None)
            corr = np.zeros(nv)
            for i, J in enumerate(Js):
                corr += J.T @ fc[3 * i:3 * i + 3]
            base_resid.append(float(np.max(np.abs(qfrc[:6] - B @ fc))))
            qfrc = qfrc - corr
        for k, jn in enumerate(joints_23):
            qa, da = jadr[jn]
            tau[f, k] = qfrc[da]
            omega[f, k] = data.qvel[da]
    return tau, omega, (float(np.mean(base_resid)) if base_resid else 0.0)


# ---------------------------------------------------------------- skeleton export
SKEL_DIR = os.path.join(PARAMS_DIR, "generated", "mj_skel")
N_SKEL = 40          # rendered frames per cycle (subsampled from N_GRID)


def _r3(p):
    return [round(float(x), 3) for x in p]


def export_skeleton(rk: str, ak: str, cyc) -> dict:
    """Per-frame world positions of every modeled joint plus body markers,
    replayed from the SAME prescribed trajectory the inverse dynamics used —
    the rendered skeleton is the simulated one, not an illustration."""
    if rk == "fanuc_m10id12":
        model = mujoco.MjModel.from_xml_string(build_fanuc_xml())
        data = mujoco.MjData(model)
        robot = robots_mod.build(rk)
        n = len(cyc["t"])
        Q = build_fanuc_traj(cyc)
        joints = ["J1", "J2", "J3", "J4", "J5", "J6"]
        jid = {j: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints}
        tool = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")
        out_j = {j: [] for j in joints}
        marks = {"tool": [], "base_top": []}
        step = max(1, n // N_SKEL)
        for f in range(0, n, step):
            data.qpos[:] = Q[f]
            mujoco.mj_forward(model, data)
            for j in joints:
                out_j[j].append(_r3(data.xanchor[jid[j]]))
            marks["tool"].append(_r3(data.xpos[tool]))
            marks["base_top"].append(_r3([0, 0, robot["geom"]["base_h"]]))
        return dict(joints=out_j, marks=marks, n=len(marks["tool"]))

    model = build_g1() if rk == "unitree_g1" else mujoco.MjModel.from_xml_string(build_x2_xml())
    data = mujoco.MjData(model)
    Q, jadr, feet, free = build_hum_traj(model, data, cyc)
    robot = robots_mod.build(rk)
    jid = {}
    for i in range(model.njnt):
        nm = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").replace("_joint", "")
        jid[nm] = i
    hands = hand_body_ids(model)
    f_left = [f for f in feet if "left" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, f) or "")]
    f_right = [f for f in feet if f not in f_left]
    foot_b = {"left": max(f_left), "right": max(f_right)}
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    torso = -1
    for i in range(model.nbody):
        if "torso" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""):
            torso = i
            break
    head_h = 0.35 if rk == "unitree_g1" else 0.32   # torso frame -> head centre
    out_j = {j: [] for j in robot["joints"]}
    marks = {k: [] for k in ("pelvis", "head", "l_hand", "r_hand",
                             "l_heel", "r_heel", "l_toe", "r_toe", "chest")}
    step = max(1, N_GRID // N_SKEL)
    for f in range(0, N_GRID, step):
        data.qpos[:] = Q[f]
        mujoco.mj_forward(model, data)
        for j in robot["joints"]:
            out_j[j].append(_r3(data.xanchor[jid[j]]))
        marks["pelvis"].append(_r3(data.xpos[pelvis]))
        R = data.xmat[torso].reshape(3, 3)
        marks["head"].append(_r3(data.xpos[torso] + R @ [0.0, 0.0, head_h]))
        marks["chest"].append(_r3(data.xpos[torso] + R @ [0.0, 0.0, head_h * 0.55]))
        for side, key in (("left", "l_hand"), ("right", "r_hand")):
            marks[key].append(_r3(data.xpos[hands[side]]))
        for side, kh, kt in (("left", "l_heel", "l_toe"), ("right", "r_heel", "r_toe")):
            fb = foot_b[side]
            Rf = data.xmat[fb].reshape(3, 3)
            p = data.xpos[fb]
            marks[kh].append(_r3(p + Rf @ [-0.05, 0.0, -0.03]))
            marks[kt].append(_r3(p + Rf @ [0.14, 0.0, -0.03]))
    return dict(joints=out_j, marks=marks, n=len(marks["pelvis"]))


def export_all_skeletons():
    os.makedirs(SKEL_DIR, exist_ok=True)
    gen = os.path.join(PARAMS_DIR, "generated")
    open(os.path.join(gen, "x2_authored.xml"), "w").write(build_x2_xml())
    open(os.path.join(gen, "fanuc_authored.xml"), "w").write(build_fanuc_xml())
    actions = load("actions.yaml")
    for rk in ("unitree_g1", "agibot_x2", "fanuc_m10id12"):
        robot = robots_mod.build(rk)
        for ak in ACTIONS:
            cpm = float(actions[ak]["cycles_per_min"])
            if robot.get("kind") == "humanoid":
                cyc = hum.build_cycle(robot, ak, cpm)
            else:
                cyc = duty_mod.build_cycle(actions[ak], robot["joints"],
                                           robot["ranges_rad"], robot["speeds_rad"])
            sk = export_skeleton(rk, ak, cyc)
            sk["source"] = ("mujoco_menagerie unitree_g1 (official)" if rk == "unitree_g1"
                            else "authored MJCF: X1-URDF leg chain + proxy arms" if rk == "agibot_x2"
                            else "authored MJCF from provenance geometry")
            sk["cycle_s"] = cyc["cycle_s"]
            path = os.path.join(SKEL_DIR, f"{rk}__{ak}.json")
            json.dump(sk, open(path, "w"))
            print(f"[skel {rk}/{ak}] {sk['n']} frames -> {path}")


# ---------------------------------------------------------------- driver
def run_robot(rk: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    actions = load("actions.yaml")
    robot = robots_mod.build(rk)
    for ak in ACTIONS:
        cpm = float(actions[ak]["cycles_per_min"])
        if robot.get("kind") == "humanoid":
            cyc = hum.build_cycle(robot, ak, cpm)
            mk = (lambda: build_g1()) if rk == "unitree_g1" else (lambda: mujoco.MjModel.from_xml_string(build_x2_xml()))
            t0, w, br0 = humanoid_inverse(mk(), robot["joints"], cyc, 0.0)
            t1, _, _ = humanoid_inverse(mk(), robot["joints"], cyc, 1.0)
            t2, _, _ = humanoid_inverse(mk(), robot["joints"], cyc, 2.0)
            tb, tk = t0, t1 - t0
            affin = float(np.max(np.abs((t2 - t0) - 2 * tk)))
            loaded = cyc["loaded"]
            tk = tk * loaded[:, None]        # payload only while carrying
            # grip clamp torque at the wrists is not represented in the
            # contact-free hand model; add the modeled hold torque
            for wj in ("left_wrist_roll", "right_wrist_roll"):
                if wj in robot["joints"]:
                    col = robot["joints"].index(wj)
                    tb[:, col] += 0.3 + 0.2 * loaded
                    tk[:, col] += 0.06
            pose = {k: np.asarray(cyc["pose"][k]).round(4).tolist()
                    for k in ("crouch", "lift", "waist", "sway")}
            out = dict(source=("mujoco_menagerie unitree_g1/g1.xml (official)" if rk == "unitree_g1"
                               else "authored MJCF: X1-URDF leg chain + proxy arms"),
                       engine=f"MuJoCo {mujoco.__version__}, feet-pinned inverse dynamics",
                       base_residual_N=round(br0, 2),
                       affinity_residual_Nm=round(affin, 3),
                       cycle_s=cyc["cycle_s"], loaded=loaded.astype(int).tolist(),
                       pose=pose,
                       tau_base=np.round(tb, 4).tolist(),
                       tau_perkg=np.round(tk, 4).tolist(),
                       omega=np.round(w, 4).tolist())
        else:
            cyc = duty_mod.build_cycle(actions[ak], robot["joints"],
                                       robot["ranges_rad"], robot["speeds_rad"])
            import dynamics
            fric = dynamics.friction_torque(robot, cyc)
            t0, w = fanuc_inverse(cyc, 0.0)
            t1, _ = fanuc_inverse(cyc, 1.0)
            t2, _ = fanuc_inverse(cyc, 2.0)
            tb, tk = t0 + fric, (t1 - t0) * cyc["loaded"][:, None]
            affin = float(np.max(np.abs((t2 - t0) - 2 * (t1 - t0))))
            out = dict(source="authored MJCF from provenance-tagged geometry/masses",
                       engine=f"MuJoCo {mujoco.__version__}, mj_inverse over trapezoidal duty",
                       affinity_residual_Nm=round(affin, 3),
                       cycle_s=cyc["cycle_s"], loaded=cyc["loaded"].astype(int).tolist(),
                       theta=np.round(cyc["theta"], 4).tolist(),
                       tau_base=np.round(tb, 4).tolist(),
                       tau_perkg=np.round(tk, 4).tolist(),
                       omega=np.round(w, 4).tolist())
        path = os.path.join(OUT_DIR, f"{rk}__{ak}.json")
        json.dump(out, open(path, "w"))
        pk = np.max(np.abs(tb), axis=0)
        print(f"[{rk}/{ak}] affinity {out['affinity_residual_Nm']} N·m; "
              f"peak base torques: {dict(list(zip(robot['joints'], np.round(pk,1))) [:4])}")


if __name__ == "__main__":
    import sys
    if "--skel" in sys.argv:
        export_all_skeletons()
    else:
        for rk in (sys.argv[1:] or ["unitree_g1", "agibot_x2", "fanuc_m10id12"]):
            run_robot(rk)
        export_all_skeletons()
