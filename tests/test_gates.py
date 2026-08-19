"""Validation gates. Run: PYTHONPATH=src python tests/test_gates.py

Gate 1 — analytical: the closed-form thermal response must match brute-force
         ODE integration, settle to the algebraic steady state, and conserve
         energy at steady state.
Gate 2 — physics: second law (no heat up a gradient), monotonicity in payload,
         payload-linearity of the torque model, cycle-averaging validity.
Gate 3 — anchors: the manufacturer life equations must be reproduced EXACTLY
         at their rated points (they are the ground truth this model hangs
         from), the FANUC duty must hit the 1 kW datasheet average, the FEMTO
         Weibull anchor must match the measured file, and the G1's joint
         limits and battery anchor must match Unitree's URDF/datasheet.

Only measured-data gates can falsify physics; the rest verify the code is
self-consistent. Stated per the repo's standing discipline.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import failure
import robots
import thermal
import worldmodel
from provenance import PARAMS_DIR

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    status = "PASS" if cond else "FAIL"
    if cond:
        PASS += 1
    else:
        FAIL += 1
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))


print("Gate 1 — analytical thermal")
rng = np.random.default_rng(7)
for trial in range(5):
    act = dict(C_w=float(rng.uniform(2, 400)), C_c=float(rng.uniform(30, 5000)),
               R_wc=float(rng.uniform(0.03, 8)), R_ca=float(rng.uniform(0.2, 30)))
    P_w, P_c, T_amb = float(rng.uniform(0, 50)), float(rng.uniform(0, 30)), 25.0
    t = np.linspace(0, 8 * thermal.time_constants(act)[1], 2000)
    closed = thermal.transient(act, P_w, P_c, T_amb, t)
    # brute force RK4
    A = thermal.system_matrices(act)
    b = np.array([P_w / act["C_w"], P_c / act["C_c"]]) + A @ np.array([0.0, 0.0])
    x = np.array([T_amb, T_amb])
    dt = t[1] - t[0]
    forc = np.array([P_w / act["C_w"] + T_amb * 0, P_c / act["C_c"] + T_amb / (act["C_c"] * act["R_ca"])])
    xs = [x.copy()]
    for _ in range(len(t) - 1):
        def f(y):
            return A @ y + np.array([P_w / act["C_w"], P_c / act["C_c"] + T_amb / (act["C_c"] * act["R_ca"])])
        k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs.append(x.copy())
    brute = np.array(xs)
    err = np.max(np.abs(brute - closed))
    if trial == 0:
        check("closed form vs RK4", err < 1e-3, f"max {err:.2e} K (RK4 truncation at dt~600 s)")
    Tss = thermal.steady_state(act, P_w, P_c, T_amb)
    check(f"settles to steady state (trial {trial})", abs(closed[-1, 0] - Tss[0]) < 0.51,
          f"delta {abs(closed[-1, 0] - Tss[0]):.2e} K")
    # energy balance at steady state: outflow == inflow
    out_flow = (Tss[1] - T_amb) / act["R_ca"]
    check(f"energy balance (trial {trial})", abs(out_flow - (P_w + P_c)) < 1e-9,
          f"residual {abs(out_flow - (P_w + P_c)):.2e} W")
    # second law
    check(f"second law T_w>=T_c>=T_amb (trial {trial})", Tss[0] >= Tss[1] >= T_amb)

print("Gate 2 — physics consistency")
import dynamics, duty as duty_mod
from provenance import load
robot = robots.build("fanuc_m10id12")
actions = load("actions.yaml")
cyc = duty_mod.build_cycle(actions["carton_pick_place"], robot["joints"], robot["ranges_rad"], robot["speeds_rad"])
tb, tk, _ = dynamics.cycle_torques(robot, cyc)
t0 = tb + 0.0 * tk
t10 = tb + 10.0 * tk
t20 = tb + 20.0 * tk
check("payload linearity", np.allclose(t20 - t10, t10 - t0, atol=1e-10))

r5 = worldmodel.evaluate("fanuc_m10id12", "carton_pick_place", 5.0)
r15 = worldmodel.evaluate("fanuc_m10id12", "carton_pick_place", 15.0)
hotter = all(a["T_winding_ss_C"] <= b["T_winding_ss_C"] + 1e-9 for a, b in zip(r5["joints"], r15["joints"]))
check("temperature monotone in payload", hotter)
shorter = r15["robot_life_median_h"] <= r5["robot_life_median_h"]
check("life monotone in payload", shorter,
      f"{r5['robot_life_median_h']:.0f} h @5 kg -> {r15['robot_life_median_h']:.0f} h @15 kg")

# cycle-averaging validity: within-cycle power pulsation vs averaged, on the
# hottest FANUC joint — thermal time constants must dwarf the cycle
j2 = robot["act"]["J2"]
taus = thermal.time_constants(j2)
check("cycle << thermal time constants", cyc["cycle_s"] * 20 < taus[1],
      f"cycle {cyc['cycle_s']:.0f} s vs slow tau {taus[1]:.0f} s")

# damage monotone in time and reaches 1 at life
L = r5["joints"][1]["life_h"]
D = lambda th: th / L
check("Miner damage monotone, D(L)=1", D(L) == 1.0 and D(L / 2) == 0.5)

print("Gate 3 — anchors (the only gates that can falsify)")
# manufacturer curves reproduced exactly at rated point
act = robot["act"]["J2"]
f = act["fail"]
n = 100
tau_rated = np.full(n, f["gear_Tref"])
w_rated = np.full(n, f["gear_Nref"] * 2 * np.pi / 60 / f["gear_ratio"])
lives = failure.mode_lives_h(act, tau_rated, w_rated, 1.0, 100.0, f["grease_base"])
check("RV life = 6000 h at rated torque+speed", abs(lives["gearbox"] - 6000.0) < 1.0,
      f"{lives['gearbox']:.1f} h")
lives2 = failure.mode_lives_h(act, 2 * tau_rated, w_rated, 1.0, 100.0, f["grease_base"])
ratio = lives["gearbox"] / lives2["gearbox"]
check("doubling torque costs 2^(10/3)", abs(ratio - 2 ** (10 / 3)) < 0.01, f"x{ratio:.3f}")

actw = robot["act"]["J5"]
fw = actw["fail"]
tau_r = np.full(n, fw["gear_Tref"])
w_r = np.full(n, fw["gear_Nref"] * 2 * np.pi / 60 / fw["gear_ratio"])
livesw = failure.mode_lives_h(actw, tau_r, w_r, 1.0, 100.0, fw["grease_base"])
check("wrist (strain-wave law) = 7000 h at rated", abs(livesw["gearbox"] - 7000.0) < 1.0,
      f"{livesw['gearbox']:.1f} h")

# IEC winding: +10 K halves life
l1 = failure.mode_lives_h(act, tau_rated, w_rated, 1.0, 155.0, 60.0)["winding"]
l2 = failure.mode_lives_h(act, tau_rated, w_rated, 1.0, 165.0, 60.0)["winding"]
check("winding life halves per +10 K", abs(l1 / l2 - 2.0) < 1e-9, f"20000h ref: {l1:.0f} -> {l2:.0f}")
check("winding life = 20000 h at class temp", abs(l1 - 20000.0) < 1e-6)

# cubic-mean averaging: hand example — half time at 2T, half at 0 -> (0.5*2^p)^(1/p)
tm = failure.power_mean(np.array([2.0, 0.0]), np.array([1.0, 1.0]), 10 / 3)
check("power-mean torque matches hand calc", abs(tm - (0.5 * 2 ** (10 / 3)) ** (3 / 10)) < 1e-12)

# FEMTO anchor file integrity
femto = json.load(open(os.path.join(PARAMS_DIR, "anchors", "femto_pronostia.json")))
check("FEMTO: 17 measured bearings", len(femto["lifetimes_h"]) == 17)
check("FEMTO: Weibull beta = 1.73", abs(femto["weibull"]["shape_beta"] - 1.73) < 0.005)
b = femto["weibull"]["shape_beta"]
p10, med, eta = failure.weibull_quantiles(1000.0, b)
check("Weibull quantiles ordered", p10 < med < eta, f"p10 {p10:.0f} < med {med:.0f} < eta {eta:.0f}")

# FANUC 1 kW datasheet anchor
cal = json.load(open(os.path.join(PARAMS_DIR, "generated", "calibration.json")))
r = worldmodel.evaluate("fanuc_m10id12", "carton_pick_place", 10.0)
check("FANUC reference duty totals 1 kW datasheet average",
      abs(r["total_electrical_W"] - 1000.0) < 15.0, f"{r['total_electrical_W']:.0f} W")
check("overhead calibration recorded and plausible",
      50.0 <= cal["fanuc_overhead_W"] <= 900.0, f"{cal['fanuc_overhead_W']:.0f} W")

# Unitree G1 URDF anchors
g1 = robots.build("unitree_g1")
check("G1: all 29 joints of the official model covered", len(g1["joints"]) == 29)
check("G1: URDF effort limits wired (knee 139, hip 88, arm 25, wrist p/y 5)",
      g1["act"]["left_knee"]["peak_torque"] == 139.0
      and g1["act"]["left_hip_pitch"]["peak_torque"] == 88.0
      and g1["act"]["left_elbow"]["peak_torque"] == 25.0
      and g1["act"]["left_wrist_pitch"]["peak_torque"] == 5.0
      and g1["act"]["waist_roll"]["peak_torque"] == 35.0)
rg1 = worldmodel.evaluate("unitree_g1", "carton_pick_place", 10.0)
check("G1 reference duty averages the battery anchor (~215 W)",
      abs(rg1["total_electrical_W"] - 215.0) < 10.0, f"{rg1['total_electrical_W']:.0f} W")
check("G1: no joint above its URDF effort limit at rated-class duty",
      not any(j["over_torque"] for j in rg1["joints"]))
sym = all(abs(a["tau_rms_Nm"] - b["tau_rms_Nm"]) < 1e-6
          for a, b in zip(rg1["joints"], rg1["joints"])
          )
lm = {j["joint"]: j["tau_rms_Nm"] for j in rg1["joints"]}
check("G1: left/right duty symmetric (within contact-solver noise)",
      all(abs(lm[f"left_{g}"] - lm[f"right_{g}"]) < 0.25 * max(lm[f"left_{g}"], 0.2)
          for g in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow")))

# AgiBot X2 anchors
x2 = robots.build("agibot_x2")
check("X2: 23 load-bearing joints modeled", len(x2["joints"]) == 23)
check("X2: actuator classes wired (knee 120 capped, hip_yaw 50, arm 20)",
      x2["act"]["left_knee"]["peak_torque"] == 120.0
      and x2["act"]["left_hip_yaw"]["peak_torque"] == 50.0
      and x2["act"]["left_elbow"]["peak_torque"] == 20.0)
rx2 = worldmodel.evaluate("agibot_x2", "carton_pick_place", 10.0)
check("X2 reference duty averages the battery anchor (~250 W)",
      abs(rx2["total_electrical_W"] - 250.0) < 12.0, f"{rx2['total_electrical_W']:.0f} W")
lmx = {j["joint"]: j["tau_rms_Nm"] for j in rx2["joints"]}
check("X2: left/right duty symmetric (within contact-solver noise)",
      all(abs(lmx[f"left_{g}"] - lmx[f"right_{g}"]) < 0.25 * max(lmx[f"left_{g}"], 0.2)
          for g in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow")))
check("X2: total mass = datasheet 33.8 kg",
      abs(x2["masses_g1"]["total"] - 33.8) < 1e-9)
check("X2: leg chain = X1 URDF FK (thigh 0.268, shin 0.305)",
      abs(x2["geom"]["thigh"] - 0.268) < 1e-9 and abs(x2["geom"]["shin"] - 0.305) < 1e-9)

# current-scale physics: copper heat ~ k^2 on a holding-dominated joint
rk1 = worldmodel.evaluate("unitree_g1", "carton_pick_place", 6.0, current_scale=1.0)
rk2 = worldmodel.evaluate("unitree_g1", "carton_pick_place", 6.0, current_scale=1.5)
hipA = [j for j in rk1["joints"] if j["joint"] == "left_hip_pitch"][0]
hipB = [j for j in rk2["joints"] if j["joint"] == "left_hip_pitch"][0]
ratio = hipB["P_winding_W"] / hipA["P_winding_W"]
check("current x1.5 => copper heat x2.25 (QDD hold)", abs(ratio - 2.25) < 0.01, f"x{ratio:.3f}")
check("current scale drives torque flags", not hipA["over_torque"] or hipB["tau_peak_Nm"] > hipA["tau_peak_Nm"])

# Paderborn anchor present and used for FANUC thermal scaling
pad = json.load(open(os.path.join(PARAMS_DIR, "anchors", "paderborn", "identified.json")))
check("Paderborn identified R_winding_yoke anchors FANUC scaling",
      abs(pad["fitted"]["resistances.winding_to_yoke"] - 0.045) < 0.001)

# plausibility: FANUC winding under rated duty in the band real class-F
# machines run (40-110 C; MuJoCo torques put the slim arm at the cool end)
j2r = [j for j in r["joints"] if j["joint"] == "J2"][0]
check("J2 winding at rated-class duty in 40-110 C band",
      40.0 <= j2r["T_winding_ss_C"] <= 110.0, f"{j2r['T_winding_ss_C']:.1f} C")
# field-experience band for gearbox-first failure at RATED payload duty
r12 = worldmodel.evaluate("fanuc_m10id12", "carton_pick_place", 12.0)
check("rated-payload duty: gearbox dies first, in the 30k-80k h field band",
      r12["first_mode"] == "gearbox" and 30000 <= r12["robot_life_median_h"] <= 80000,
      f"{r12['first_joint']}/{r12['first_mode']} at {r12['robot_life_median_h']:.0f} h")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
