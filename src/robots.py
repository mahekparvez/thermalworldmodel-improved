"""Robot models assembled from the sourced parameter files.

Produces a uniform structure the rest of the pipeline consumes:
  joints, ranges/speeds, planar lift-chain geometry, per-joint actuator
  electrical + thermal + failure parameters.
"""
from __future__ import annotations

import numpy as np

from provenance import load_robot, val

G = 9.80665


def build(key: str) -> dict:
    if key == "so101":
        return _build_so101()
    if key == "fanuc_m10id12":
        return _build_fanuc()
    raise KeyError(key)


def _build_so101() -> dict:
    r = load_robot("so101")
    kin = r["kinematics"]
    L2, L3, L5 = kin["upper_arm_m"], kin["forearm_m"], kin["wrist_m"]
    Lg = kin["gripper_m"]
    m = {k: val(r["links"], k, "mass_kg") for k in ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")}
    a = r["actuator"]
    joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    # URDF limits (rad) and a shared velocity cap from the datasheet no-load
    # speed derated 40% under load
    w_max = float(a["no_load_speed_rpm"]) * 2 * np.pi / 60 * 0.6
    ranges = {"shoulder_pan": 3.84, "shoulder_lift": 3.49, "elbow_flex": 3.38,
              "wrist_flex": 3.32, "wrist_roll": 5.59, "gripper": 1.92}
    stall_T = float(a["stall_torque_Nm"])
    act = {}
    for j in joints:
        act[j] = dict(
            kind="servo",
            rated_torque=stall_T / 4.0,      # sustained-thermal reference (recorded in yaml as T_ref)
            peak_torque=stall_T,
            kt_out=float(a["kt_output_Nm_per_A"]),
            R_ohm=float(a["terminal_resistance_ohm"]),
            I_noload=float(a["no_load_current_A"]),
            V=float(a["supply_voltage_V"]),
            gear_eff=float(a["gear_efficiency"]),
            gear_ratio=float(a["gear_ratio"]),
            # thermal 2-node
            C_w=float(r["thermal"]["winding_C_J_per_K"]),
            C_c=float(r["thermal"]["case_C_J_per_K"]),
            R_wc=float(r["thermal"]["R_winding_case_K_per_W"]),
            R_ca=float(r["thermal"]["R_case_ambient_K_per_W"]),
            T_warn=float(a["temp_warn_C"]),
            T_crit=float(a["temp_protect_C"]),
            # failure
            fail=dict(
                gear_Lref=val(r["failure"], "gearbox", "L_ref_h"),
                gear_Tref=val(r["failure"], "gearbox", "T_ref_Nm"),
                gear_p=val(r["failure"], "gearbox", "p_exponent"),
                brush_Lref=val(r["failure"], "motor_brush", "L_ref_h"),
                brush_Iref=float(a["stall_current_A"]) / 4.0,
                brush_wref=w_max * 0.5,
                wind_Lref=val(r["failure"], "winding", "L_ref_h"),
                wind_Tclass=val(r["failure"], "winding", "T_class_C"),
                wind_halve_K=10.0,
                brg_Lref=val(r["failure"], "bearing", "L10_ref_h"),
                brg_Tref=stall_T / 4.0,
                brg_wref=w_max * 0.25,
                weibull_beta=val(r["failure"], "weibull_beta"),
                grease_base=val(r["failure"], "grease_rule", "base_C") if isinstance(r["failure"]["grease_rule"], dict) else 70.0,
                grease_halve_K=15.0,
                enc_mtbf=None,
            ),
        )
    fric_coul = float(a["kt_output_Nm_per_A"]) * float(a["no_load_current_A"])
    return dict(
        key="so101", name="SO-101", joints=joints,
        lift_joints=["shoulder_lift", "elbow_flex", "wrist_flex"],
        yaw_joint="shoulder_pan", roll_joints=["wrist_roll"], grip_joint="gripper",
        ranges_rad=ranges, speeds_rad={j: w_max for j in joints},
        geom=dict(base_h=kin["base_height_m"], L2=L2, L3=L3, L5=L5, Lg=Lg,
                  reach=L2 + L3 + L5 + Lg),
        masses=dict(upper=m["upper_arm"], fore=m["lower_arm"], wrist=m["wrist"], hand=m["gripper"]),
        nominal_pose=dict(a2=1.15, rel3=-1.55, rel5=0.25),  # rad, mid-workspace
        friction=dict(coul={j: fric_coul for j in joints},
                      visc={j: fric_coul / w_max for j in joints}),
        grip_hold_torque=0.30,   # ESTIMATED (N m at gripper while clamping)
        payload_rated=val(r["meta"], "payload_rated_kg"),
        payload_mode="proportional", payload_ref=12.0,
        act=act,
        overhead_W=2.0,          # bus + controller idle electronics, ESTIMATED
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
        overhead_W=250.0,        # R-30iB controller + drives idle, ESTIMATED; scaled by 1 kW anchor calibration
        ambient_default=25.0,
        avg_power_anchor_W=val(r["meta"], "avg_power_kW") * 1000.0,
    )
