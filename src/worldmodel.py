"""World model: (robot, action, payload, ambient, time) -> heat + damage + time-to-failure.

State per joint: [T_winding, T_case, D_gearbox, D_bearing, D_winding, D_brush?]
Temperatures evolve on minutes-hours; damage on thousands of hours. The model
is a state-space system evaluated in closed form:

  1. duty.build_cycle       action -> joint kinematic traces (one cycle)
  2. dynamics.cycle_torques -> payload-linear torque traces
  3. electrical.*_losses    -> per-joint copper / gear+iron losses
  4. thermal.transient      -> exact two-exponential temperature response
  5. failure.mode_lives_h   -> per-mode life at this duty & temperature
  6. Miner accumulation     -> D_m(t) = t / L_m ; joint dies at min_m t = L_m
     spread by the FEMTO-fitted Weibull (beta = 1.73) into P10/median bands.

The FANUC electrical scale is calibrated ONCE against the 1 kW datasheet
average power on the 10 kg carton duty; the scalar is recorded in
params/generated/calibration.json, never hidden.
"""
from __future__ import annotations

import json
import os

import numpy as np

import duty as duty_mod
import dynamics
import electrical
import failure
import humanoid
import robots
import thermal
from provenance import load, PARAMS_DIR

GEN_DIR = os.path.join(PARAMS_DIR, "generated")
_CAL_CACHE: dict = {}


def _actions_raw():
    return load("actions.yaml")


def map_payload(robot: dict, user_kg: float) -> float:
    if robot["payload_mode"] == "absolute":
        return user_kg
    return user_kg / robot["payload_ref"] * robot["payload_rated"]


def _cycle(robot: dict, action_key: str):
    actions = _actions_raw()
    if robot.get("kind") == "humanoid":
        cpm = float(actions[action_key]["cycles_per_min"])
        return humanoid.build_cycle(robot, action_key, cpm)
    return duty_mod.build_cycle(actions[action_key], robot["joints"],
                                robot["ranges_rad"], robot["speeds_rad"])


MJ_DIR = os.path.join(GEN_DIR, "mj_duty")


def _torques(robot: dict, cyc: dict, action_key: str | None = None):
    """(tau_base, tau_perkg); omega written into cyc. Torque source of truth
    is the cached MuJoCo simulation (src/mjsim.py) — official menagerie G1
    model, X1-URDF-derived X2, authored FANUC — with the quasi-static chains
    as documented fallback when a cache is missing."""
    if action_key:
        path = os.path.join(MJ_DIR, f"{robot['key']}__{action_key}.json")
        if os.path.exists(path):
            d = json.load(open(path))
            cyc["omega"] = np.array(d["omega"])
            return np.array(d["tau_base"]), np.array(d["tau_perkg"])
    if robot.get("kind") == "humanoid":
        tb, tk, om = humanoid.cycle_torques(robot, cyc)
        cyc["omega"] = om
        return tb, tk
    tb, tk, _ = dynamics.cycle_torques(robot, cyc)
    tb = tb + dynamics.friction_torque(robot, cyc)
    return tb, tk


def joint_powers(robot: dict, cyc, tau_traces, cal: float = 1.0):
    """Cycle-average P_winding, P_case, P_elec per joint."""
    out = []
    for i, j in enumerate(robot["joints"]):
        act = robot["act"][j]
        tau = tau_traces[:, i]
        w = cyc["omega"][:, i]
        if act["kind"] == "qdd":
            P_cu, P_case, P_el, _ = electrical.qdd_losses(act, tau, w, cal)
        elif act["kind"] == "pmsm":
            P_cu, P_case, P_el, _ = electrical.pmsm_losses(act, tau, w)
        else:
            P_cu, P_case, P_el, _ = electrical.servo_losses(act, tau, w)
        out.append((float(np.mean(P_cu)), float(np.mean(P_case)), float(np.mean(P_el))))
    return out


def calibrate_humanoid(robot_key: str) -> float:
    """Reconcile the carton reference duty (10 kg factory framing,
    proportionally mapped) with the robot's battery/runtime anchor.

    The anchor (battery Wh / published runtime) covers everything the real
    robot spends: walking, continuous balance stabilization, compute — not
    just the smooth manipulation choreography simulated here. Forcing the
    whole anchor into joint copper would inflate the copper coefficient far
    beyond motor physics, so the copper coefficient stays at its per-class
    seed (cal = 1) and the gap to the anchor is booked as a recorded
    balance/locomotion overhead — the humanoid analogue of the FANUC
    controller-overhead calibration. Only if the seed-copper duty already
    exceeds the anchor is the coefficient scaled down (cal < 1)."""
    robot = robots.build(robot_key)
    cyc = _cycle(robot, "carton_pick_place")
    tb, tk = _torques(robot, cyc, "carton_pick_place")
    tau = tb + map_payload(robot, 10.0) * tk
    anchor = robot["avg_power_anchor_W"]

    def total(cal):
        return robot["overhead_W"] + sum(x[2] for x in joint_powers(robot, cyc, tau, cal))

    mech = total(0.0)
    t1 = total(1.0)
    if t1 <= anchor:
        cal = 1.0
        balance = anchor - t1
    else:
        cal = float(np.clip((anchor - mech) / max(t1 - mech, 1e-9), 0.02, 1.0))
        balance = max(anchor - total(cal), 0.0)
    os.makedirs(GEN_DIR, exist_ok=True)
    path = os.path.join(GEN_DIR, "calibration.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.update({f"{robot_key}_copper_cal": cal, f"{robot_key}_balance_W": balance,
                 f"{robot_key}_mech_only_W": mech,
                 f"{robot_key}_uncal_total_W": t1, f"{robot_key}_anchor_W": anchor,
                 f"{robot_key}_note": "copper coefficient held at its motor-physics seed; the battery-anchor gap is booked as balance/locomotion overhead (recorded), not as joint heat."})
    json.dump(data, open(path, "w"), indent=1)
    return cal


def get_hum_cal(robot_key: str) -> float:
    if robot_key not in _CAL_CACHE:
        path = os.path.join(GEN_DIR, "calibration.json")
        if os.path.exists(path) and f"{robot_key}_copper_cal" in json.load(open(path)):
            _CAL_CACHE[robot_key] = json.load(open(path))[f"{robot_key}_copper_cal"]
        else:
            _CAL_CACHE[robot_key] = calibrate_humanoid(robot_key)
    return _CAL_CACHE[robot_key]


def calibrate_fanuc() -> float:
    """Solve the controller/drive idle overhead so the 10 kg carton reference
    duty totals the FANUC datasheet 1 kW average. Per-joint loss physics is
    NOT touched — the overhead is the one number FANUC doesn't publish and
    the datasheet total constrains. Recorded, not hidden."""
    robot = robots.build("fanuc_m10id12")
    cyc = _cycle(robot, "carton_pick_place")
    tb, tk = _torques(robot, cyc, "carton_pick_place")
    tau = tb + 10.0 * tk
    anchor = robot["avg_power_anchor_W"]
    joints_W = sum(x[2] for x in joint_powers(robot, cyc, tau))
    overhead = float(np.clip(anchor - joints_W, 50.0, 900.0))
    os.makedirs(GEN_DIR, exist_ok=True)
    path = os.path.join(GEN_DIR, "calibration.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.update({"fanuc_overhead_W": overhead,
                 "joints_total_W": joints_W, "anchor_W": anchor,
                 "duty": "carton_pick_place @ 10 kg",
                 "note": "overhead = datasheet 1 kW average minus modeled joint electrical on the reference duty; clamped to [50, 900] W. Per-joint loss physics is anchored to datasheet quantities only."})
    json.dump(data, open(path, "w"), indent=1)
    return overhead


def get_hum_balance(robot_key: str) -> float:
    """Recorded balance/locomotion overhead (W) solved by calibrate_humanoid."""
    ck = f"{robot_key}_balance"
    if ck not in _CAL_CACHE:
        path = os.path.join(GEN_DIR, "calibration.json")
        if os.path.exists(path) and f"{robot_key}_balance_W" in json.load(open(path)):
            _CAL_CACHE[ck] = json.load(open(path))[f"{robot_key}_balance_W"]
        else:
            calibrate_humanoid(robot_key)
            _CAL_CACHE[ck] = json.load(open(path))[f"{robot_key}_balance_W"]
    return _CAL_CACHE[ck]


def get_overhead(robot: dict) -> float:
    if robot["key"] != "fanuc_m10id12":
        base = robot["overhead_W"]
        if robot.get("kind") == "humanoid":
            base += get_hum_balance(robot["key"])
        return base
    if "fanuc" not in _CAL_CACHE:
        path = os.path.join(GEN_DIR, "calibration.json")
        if os.path.exists(path):
            _CAL_CACHE["fanuc"] = json.load(open(path))["fanuc_overhead_W"]
        else:
            _CAL_CACHE["fanuc"] = calibrate_fanuc()
    return _CAL_CACHE["fanuc"]


def _time_to_trip_h(act, P_w, P_c, ambient_C):
    """First time the winding crosses T_crit, or None if it never does."""
    T_ss = thermal.steady_state(act, P_w, P_c, ambient_C)[0]
    if T_ss <= act["T_crit"]:
        return None
    t = np.geomspace(1.0, 3600.0 * 24, 400)
    Tw = thermal.transient(act, P_w, P_c, ambient_C, t)[:, 0]
    idx = np.argmax(Tw >= act["T_crit"])
    return float(t[idx] / 3600.0)


def evaluate(robot_key: str, action_key: str, user_payload_kg: float,
             ambient_C: float = 25.0, t_hours: np.ndarray | None = None,
             current_scale: float = 1.0) -> dict:
    """current_scale multiplies every joint's commanded current (and thus
    torque) at identical motion — a drive derate (<1) or boost (>1) knob.
    Copper heat scales with the square; gear/bearing damage sees the scaled
    torque; over-torque and trip flags respond accordingly."""
    robot = robots.build(robot_key)
    cyc = _cycle(robot, action_key)
    tb, tk = _torques(robot, cyc, action_key)
    m_pay = map_payload(robot, user_payload_kg)
    tau = (tb + m_pay * tk) * current_scale
    dt = cyc["cycle_s"] / len(cyc["t"])
    cal = get_hum_cal(robot_key) if robot.get("kind") == "humanoid" else 1.0
    powers = joint_powers(robot, cyc, tau, cal)

    if t_hours is None:
        t_hours = np.array([0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 24])
    t_s = t_hours * 3600.0

    js = []
    for i, j in enumerate(robot["joints"]):
        act = robot["act"][j]
        P_w, P_c, P_el = powers[i]
        T_w_ss, T_c_ss = thermal.steady_state(act, P_w, P_c, ambient_C)
        Tt = thermal.transient(act, P_w, P_c, ambient_C, t_s)
        trip_h = _time_to_trip_h(act, P_w, P_c, ambient_C)
        # Damage is evaluated at temperatures capped at the protection/alarm
        # limit: a real drive trips there and the task stalls; the model does
        # not accumulate damage at fantasy temperatures a controller would
        # never allow. The infeasibility itself is reported separately.
        T_w_dmg = min(T_w_ss, act["T_crit"])
        T_c_dmg = min(T_c_ss, act["T_crit"] - 5.0)
        lives = failure.mode_lives_h(act, tau[:, i], cyc["omega"][:, i], dt, T_w_dmg, T_c_dmg)
        comb = failure.combine(lives)
        p10, med, eta = failure.weibull_quantiles(comb["life_h"], act["fail"]["weibull_beta"])
        taus = thermal.time_constants(act)
        js.append(dict(
            joint=j,
            P_winding_W=P_w, P_case_W=P_c, P_elec_W=P_el,
            tau_rms_Nm=float(np.sqrt(np.mean(tau[:, i] ** 2))),
            tau_peak_Nm=float(np.max(np.abs(tau[:, i]))),
            tau_cubicmean_Nm=failure.power_mean(tau[:, i], dt, act["fail"]["gear_p"]),
            omega_mean_rad_s=float(np.mean(np.abs(cyc["omega"][:, i]))),
            T_winding_ss_C=T_w_ss, T_case_ss_C=T_c_ss,
            T_winding_t=Tt[:, 0].tolist(), T_case_t=Tt[:, 1].tolist(),
            tau_thermal_fast_s=taus[0], tau_thermal_slow_s=taus[1],
            over_temp=bool(T_w_ss > act["T_crit"]),
            time_to_trip_h=trip_h,
            over_torque=bool(np.max(np.abs(tau[:, i])) > act["peak_torque"]),
            lives_h=lives, life_h=comb["life_h"], first_mode=comb["first_mode"],
            life_p10_h=p10, life_median_h=med,
            warn_h=0.7 * comb["life_h"],
        ))

    total_el = get_overhead(robot) + sum(x[2] for x in powers)
    worst = min(js, key=lambda d: d["life_h"])
    return dict(robot=robot_key, action=action_key,
                user_payload_kg=user_payload_kg, payload_on_robot_kg=m_pay,
                ambient_C=ambient_C, t_hours=t_hours.tolist(),
                cycle_s=cyc["cycle_s"], total_electrical_W=total_el,
                joints=js,
                first_joint=worst["joint"], first_mode=worst["first_mode"],
                robot_life_median_h=worst["life_median_h"], robot_life_p10_h=worst["life_p10_h"])


def sustainable_payload(robot_key: str, action_key: str, ambient_C: float = 25.0):
    """Max user-framed payload (kg) sustainable thermally, and the hard torque limit."""
    robot = robots.build(robot_key)

    def ok_thermal(m):
        r = evaluate(robot_key, action_key, m, ambient_C, np.array([1.0]))
        return all((not j["over_temp"]) and j["tau_cubicmean_Nm"] <= robot["act"][j["joint"]]["rated_torque"] * 1.15
                   for j in r["joints"])

    def ok_torque(m):
        r = evaluate(robot_key, action_key, m, ambient_C, np.array([1.0]))
        return not any(j["over_torque"] for j in r["joints"])

    def bisect(pred, lo=0.0, hi=120.0):
        if not pred(lo + 1e-6):
            return 0.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            if pred(mid):
                lo = mid
            else:
                hi = mid
        return lo

    return bisect(ok_thermal), bisect(ok_torque)
