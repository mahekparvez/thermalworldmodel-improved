"""Failure model: per-joint competing risks with catalog life laws.

Modes per joint (presence depends on actuator type):
  gearbox  — cycloidal (RV): L = K (N0/Nm)(T0/Tm)^{10/3}   [Nabtesco catalog]
             strain-wave/wrist: L = 7000 h (Tr/Tav)^3 (Nr/Nav) [HD catalog]
             servo spur train: L = L_ref (T_ref/Tm)^3.3     [ISO 6336-derived]
             all divided by grease_accel(T_case)
  bearing  — ISO 281 cube law on load ~ torque, grease-accelerated
  winding  — IEC 60034 Arrhenius: halves per +10 K over class temp
  brush    — (brushed servo only) wear ~ charge x sliding distance
  encoder  — (industrial only) constant hazard floor

Torque averaging uses the manufacturer cubic-mean (power-mean with the law's
own exponent), which is what makes short torque peaks matter:
  Tm = ( sum_i t_i |T_i|^p / sum_i t_i )^{1/p}

Scatter: deterministic lives are catalog L10-style points. They are spread
into a Weibull distribution with shape beta = 1.73, fitted by MLE on the 17
measured FEMTO-ST PRONOSTIA run-to-failure bearings (params/anchors/
femto_pronostia.json). Reported: median life and the 10%-fail time.

Damage accumulates by Miner's rule: dD/dt = 1/L(current duty, current temp);
a joint "dies" (loses accuracy or seizes — gearbox backlash, bearing grinding,
winding burnout) when D reaches 1 for any mode. Warning signs (precision
loss, noise) are flagged at D = 0.7 of the leading mechanical mode.
"""
from __future__ import annotations

import numpy as np

from scipy_free import gamma_approx  # local minimal gamma


def power_mean(tau: np.ndarray, dt: np.ndarray | float, p: float) -> float:
    w = dt if np.ndim(dt) else np.full(len(tau), float(dt))
    num = np.sum(w * np.abs(tau) ** p)
    den = np.sum(w)
    return float((num / den) ** (1.0 / p)) if den > 0 else 0.0


def grease_accel(T_case: float, base_C: float, halve_K: float) -> float:
    return 2.0 ** (max(0.0, T_case - base_C) / halve_K)


def mode_lives_h(act: dict, tau: np.ndarray, w: np.ndarray, dt: float,
                 T_w: float, T_c: float) -> dict:
    """Deterministic (L10-style) life in hours for each mode, at the given
    duty (torque/speed traces over one cycle) and steady temperatures."""
    f = act["fail"]
    lives = {}
    ga = grease_accel(T_c, f["grease_base"], f["grease_halve_K"])

    # gearbox
    p = f["gear_p"]
    Tm = power_mean(tau, dt, p)
    w_mean = float(np.mean(np.abs(w)))
    if act["kind"] == "pmsm":
        N_ratio = f["gear_Nref"] / max((w_mean * 60 / (2 * np.pi)) * f["gear_ratio"], 1e-3)
        N_ratio = min(N_ratio, 50.0)  # a nearly-static joint doesn't get infinite gear life
        lives["gearbox"] = f["gear_Lref"] * N_ratio * (f["gear_Tref"] / max(Tm, 1e-9)) ** p / ga
    else:
        lives["gearbox"] = f["gear_Lref"] * (f["gear_Tref"] / max(Tm, 1e-9)) ** p / ga

    # bearing (load ~ torque; ISO 281 cube law). L10 in HOURS scales
    # inversely with speed: L10h = 1e6/(60 n) (C/P)^3, so the reference life
    # carries a reference speed and the ratio is applied (capped like the
    # gearbox's — a near-static joint does not earn unbounded hours).
    Tm3 = power_mean(tau, dt, 3.0)
    N_brg = min(f["brg_wref"] / max(w_mean, 1e-3), 50.0)
    lives["bearing"] = f["brg_Lref"] * N_brg * (f["brg_Tref"] / max(Tm3, 1e-9)) ** 3.0 / ga

    # winding insulation (Arrhenius on winding temperature)
    lives["winding"] = f["wind_Lref"] * 2.0 ** ((f["wind_Tclass"] - T_w) / f["wind_halve_K"])

    # brush wear (brushed servo only)
    if f.get("brush_Lref"):
        I_rms = None
        if act["kind"] == "servo":
            I = np.abs(tau) / act["kt_out"] + act["I_noload"]
            I_rms = float(np.sqrt(np.mean(I ** 2)))
        ratio_I = f["brush_Iref"] / max(I_rms, 1e-6)
        ratio_w = f["brush_wref"] / max(w_mean, 1e-3)
        lives["brush"] = f["brush_Lref"] * min(ratio_I, 3.0) * min(ratio_w, 3.0)

    # encoder floor (industrial)
    if f.get("enc_mtbf"):
        lives["encoder"] = f["enc_mtbf"]

    return lives


def combine(lives: dict) -> dict:
    """Competing risks: total damage rate is the sum of mode rates."""
    rates = {m: 1.0 / L for m, L in lives.items() if L > 0 and np.isfinite(L)}
    total = sum(rates.values())
    L_comb = 1.0 / total if total > 0 else np.inf
    first = min(lives, key=lives.get)
    return {"life_h": L_comb, "first_mode": first, "rates": rates}


def weibull_quantiles(L10_h: float, beta: float):
    """Treat the deterministic life as an L10 point; return (p10, median, p63)."""
    eta = L10_h / (-np.log(0.9)) ** (1.0 / beta)
    med = eta * (np.log(2.0)) ** (1.0 / beta)
    return L10_h, med, eta


def mean_life(L10_h: float, beta: float):
    eta = L10_h / (-np.log(0.9)) ** (1.0 / beta)
    return eta * gamma_approx(1.0 + 1.0 / beta)
