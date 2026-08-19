"""Robot models assembled from the sourced parameter files.

Produces a uniform structure the rest of the pipeline consumes:
  joints, ranges/speeds, planar lift-chain geometry, per-joint actuator
  electrical + thermal + failure parameters.
"""
from __future__ import annotations

import numpy as np

from provenance import load_robot, val

G = 9.80665


HUMANOIDS = {"unitree_g1": "Unitree G1", "agibot_x2": "AgiBot X2"}


def build(key: str) -> dict:
    if key in HUMANOIDS:
        return _build_humanoid(key)
    if key == "fanuc_m10id12":
        return _build_fanuc()
    raise KeyError(key)


def _build_humanoid(key: str) -> dict:
    r = load_robot(key)
    groups = r["joint_groups"]
    joints, group_of, act = [], {}, {}
    cont_frac = val(r["actuators"], "continuous_fraction")
    mpn = val(r["actuators"], "motor_mass_per_Nm_kg")
    c_seed = val(r["actuators"], "copper_coeff_seed_W_per_Nm")
    fail = r["failure"]
    for gname, gdef in groups.items():
        eff = float(gdef["effort_Nm"]); vel = float(gdef["vel_rad_s"])
        for jn in gdef["joints"]:
            joints.append(jn); group_of[jn] = gname
            mm = max(0.25, mpn * eff)
            m_cu = 0.119 * mm
            A = 0.012 * mm ** (2.0 / 3.0)   # QDD module shell area; the whole joint housing is the heatsink
            act[jn] = dict(
                kind="qdd",
                rated_torque=cont_frac * eff, peak_torque=eff, w_max=vel,
                copper_coeff=c_seed,           # recalibrated against battery anchor
                drive_eff=0.90,
                C_w=m_cu * 385.0, C_c=(mm - m_cu) * 460.0,
                R_wc=0.045 * (mm / 30.2) ** (-2.0 / 3.0),
                R_ca=1.0 / (30.0 * A),   # QDD housing doubles as heatsink in the limb shell
                T_warn=val(r["actuators"], "T_warn_C"),
                T_crit=val(r["actuators"], "T_crit_C"),
                fail=dict(
                    gear_Lref=val(fail, "gearbox", "L_ref_h"),
                    gear_Tref=cont_frac * eff,
                    gear_p=val(fail, "gearbox", "p_exponent"),
                    brush_Lref=None,
                    wind_Lref=val(fail, "winding", "L_ref_h"),
                    wind_Tclass=val(fail, "winding", "T_class_C"),
                    wind_halve_K=10.0,
                    brg_Lref=val(fail, "bearing", "L10_ref_h"),
                    brg_Tref=cont_frac * eff,
                    brg_wref=vel * 0.25,
                    weibull_beta=val(fail, "weibull_beta"),
                    grease_base=70.0, grease_halve_K=15.0,
                    enc_mtbf=val(fail, "encoder", "mtbf_h"),
                ),
            )
    kin = r["kinematics"]
    leg = val(r["masses"], "leg_each_kg")
    return dict(
        key=key, name=HUMANOIDS[key], kind="humanoid", joints=joints,
        groups=group_of,
        geom=dict(thigh=kin["thigh_m"], shin=kin["shin_m"], torso=kin["torso_m"],
                  upper_arm=kin["upper_arm_m"], forearm_hand=kin["forearm_hand_m"],
                  hip_width=kin["hip_width_m"], pelvis_h=kin["pelvis_height_m"]),
        masses_g1=dict(total=val(r["meta"], "mass_kg"),
                       torso=val(r["masses"], "torso_head_pelvis_kg"),
                       arm=val(r["masses"], "arm_each_kg"),
                       leg=leg, thigh=leg * 0.63, below_knee=leg * 0.37,
                       forearm_hand=0.96),
        payload_rated=val(r["meta"], "payload_rated_kg"),
        payload_mode="proportional", payload_ref=12.0,
        act=act,
        overhead_W=val(r["meta"], "compute_overhead_W"),
        avg_power_anchor_W=val(r["meta"], "avg_power_anchor_W"),
        power=dict(kind="battery", V_bus=48.0,
                   Wh=val(r["meta"], "battery_Wh"),
                   note=("13S pack, ~48 V nominal (DERIVED)" if key == "unitree_g1"
                         else "500 Wh swappable pack; bus voltage unpublished, 48 V-class ESTIMATED")),
        ambient_default=25.0,
    )


def _build_fanuc() -> dict:
    r = load_robot("fanuc_m10id12")
    kin = r["kinematics"]
    L2, L3, L5 = kin["upper_arm_m"], kin["forearm_m"] , kin["wrist_m"]
    joints = ["J1", "J2", "J3", "J4", "J5", "J6"]
    ranges = {j: np.deg2rad(val(r["axes"], j, "range_deg")) for j in joints}
    speeds = {j: np.deg2rad(val(r["axes"], j, "speed_dps")) for j in joints}
    m = {k: val(r["links"], k, "mass_kg") for k in r["links"]}
    eff_rv = val(r["actuators"], "reducer_efficiency", "rv")
    eff_wr = val(r["actuators"], "reducer_efficiency", "wrist")
    eta_m = val(r["actuators"], "motor_efficiency")
    fail = r["failure"]
    act = {}
    for j in joints:
        aj = r["actuators"][j]
        Tr = val(aj, "rated_torque_Nm")
        mm = val(aj, "motor_mass_kg")
        red = aj["reducer"]
        # --- thermal scaling from the Paderborn measured anchor ---
        # Paderborn machine: 30.2 kg active mass, identified R_winding->yoke
        # 0.045 K/W, C_w = m_cu*385 with m_cu/m = 0.119.
        m_cu = 0.119 * mm
        C_w = m_cu * 385.0
        C_c = (mm - m_cu) * 460.0
        R_wc = 0.045 * (mm / 30.2) ** (-2.0 / 3.0)
        A = 0.0075 * mm ** (2.0 / 3.0)          # shell area, geometric similarity
        R_ca = 1.0 / (25.0 * A)                  # h_eff 25 W/m2K into arm casting (ESTIMATED)
        act[j] = dict(
            kind="pmsm",
            rated_torque=Tr, peak_torque=2.5 * Tr,
            w_max=float(np.deg2rad(val(r["axes"], j, "speed_dps"))),
            eta_gear=(eff_rv if red == "rv" else eff_wr), eta_motor=eta_m,
            # copper-loss fraction of rated mech power at rated torque:
            # (1-eta_m) split 70% copper / 30% iron+stray (ESTIMATED)
            C_w=C_w, C_c=C_c, R_wc=R_wc, R_ca=R_ca,
            T_warn=120.0, T_crit=155.0,          # class F pre-alarm / limit
            reducer=red,
            fail=dict(
                gear_Lref=(val(fail, "gearbox_rv", "K_rated_life_h") if red == "rv"
                           else val(fail, "gearbox_wrist", "L_ref_h")),
                gear_Tref=Tr,
                gear_p=(val(fail, "gearbox_rv", "torque_exponent") if red == "rv"
                        else val(fail, "gearbox_wrist", "torque_exponent")),
                gear_Nref=(val(fail, "gearbox_rv", "rated_input_rpm") if red == "rv"
                           else val(fail, "gearbox_wrist", "rated_input_rpm")),
                gear_ratio=121.0 if red == "rv" else 100.0,   # typical, ESTIMATED; enters via speed ratio only
                brush_Lref=None,
                wind_Lref=val(fail, "winding", "L_ref_h"),
                wind_Tclass=155.0,
                wind_halve_K=val(fail, "winding", "halve_per_K"),
                brg_Lref=val(fail, "bearing", "L10_ref_h"),
                brg_Tref=Tr,
                brg_wref=float(np.deg2rad(val(r["axes"], j, "speed_dps"))) * 0.25,
                weibull_beta=val(fail, "weibull_beta"),
                grease_base=70.0, grease_halve_K=15.0,
                enc_mtbf=val(fail, "encoder", "mtbf_h"),
            ),
        )
    speeds_arr = speeds
    return dict(
        key="fanuc_m10id12", name="FANUC M-10iD/12", joints=joints,
        lift_joints=["J2", "J3", "J5"], yaw_joint="J1", roll_joints=["J4"], grip_joint="J6",
        ranges_rad=ranges, speeds_rad=speeds_arr,
        geom=dict(base_h=kin["base_height_m"], sh_off=kin["shoulder_offset_m"],
                  L2=L2, L3=kin["elbow_offset_m"] + L3, L5=L5, Lg=0.10,
                  reach=val(r["meta"], "reach_mm") / 1000.0),
        masses=dict(upper=m["upper_arm"], fore=m["elbow"] + m["forearm"], wrist=m["wrist"], hand=m["flange"]),
        nominal_pose=dict(a2=1.05, rel3=-1.35, rel5=0.1),
        friction=dict(coul={j: 0.03 * act[j]["rated_torque"] for j in joints},
                      visc={j: 0.01 * act[j]["rated_torque"] / speeds_arr[j] for j in joints}),
        grip_hold_torque=0.0,
        payload_rated=val(r["meta"], "payload_rated_kg"),
        payload_mode="absolute", payload_ref=None,
        act=act,
        power=dict(kind="mains", V_bus=480.0, pf=0.85,
                   note="R-30iB Plus on 480 V 3-phase; pf ESTIMATED"),
        overhead_W=250.0,        # R-30iB controller + drives idle, ESTIMATED; scaled by 1 kW anchor calibration
        ambient_default=25.0,
        avg_power_anchor_W=val(r["meta"], "avg_power_kW") * 1000.0,
    )
