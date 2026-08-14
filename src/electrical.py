"""Torque/speed traces -> electrical power and loss split per joint.

Servo (legacy brushed-DC + spur-train model, retained for arm robots that
use hobby servos; output-referred):
    I(t)   = |tau_load| / kt_out + I_noload
    P_cu   = I^2 R                       (winding node) — nonzero while HOLDING
    P_gear = (1-eta_gear)/eta_gear * |tau w|             (case node)
    P_elec = P_cu + |tau w| / eta_gear

PMSM + reducer (FANUC):
    Copper loss is anchored at the motor's rated point, which is defined from
    datasheet quantities only: rated joint torque Tr at half the datasheet
    max joint speed (industrial duty rarely cruises above ~50% of max):
        P_rated_mech = Tr * 0.5 * w_max_datasheet
        P_loss_rated = P_rated_mech * (1-eta_m)/eta_m
        P_cu(t)   = 0.7 * P_loss_rated * (tau/Tr)^2     (I^2 R scaling)
        P_iron(t) = 0.3 * P_loss_rated * (|w|/(0.5 w_max))  (frequency scaling)
    This is NOT calibrated against the duty cycle itself — that would be
    circular. The only duty-level calibration is the controller overhead,
    solved once so the reference duty totals the FANUC datasheet 1 kW
    (worldmodel.calibrate_fanuc), and recorded.
"""
from __future__ import annotations

import numpy as np


def servo_losses(act: dict, tau: np.ndarray, w: np.ndarray):
    I = np.abs(tau) / act["kt_out"] + act["I_noload"]
    P_cu = I ** 2 * act["R_ohm"]
    P_mech = np.abs(tau * w)
    P_gear = P_mech * (1.0 - act["gear_eff"]) / act["gear_eff"]
    P_elec = P_cu + P_mech / act["gear_eff"]
    return P_cu, P_gear, P_elec, I


def pmsm_losses(act: dict, tau: np.ndarray, w: np.ndarray, cal: float = 1.0):
    """`cal` is retained for interface stability but is 1.0 by design now."""
    Tr = act["rated_torque"]
    w_half = 0.5 * act["w_max"]
    P_mech = np.abs(tau * w)
    P_gear = P_mech * (1.0 - act["eta_gear"]) / act["eta_gear"]
    P_loss_rated = Tr * w_half * (1.0 - act["eta_motor"]) / act["eta_motor"]
    P_cu = 0.7 * P_loss_rated * (np.abs(tau) / Tr) ** 2
    P_iron = 0.3 * P_loss_rated * (np.abs(w) / w_half)
    P_elec = P_mech / act["eta_gear"] + P_cu + P_iron
    return P_cu, P_gear + P_iron, P_elec, None


def qdd_losses(act: dict, tau, w, cal: float = 1.0):
    """Quasi-direct-drive joint (Unitree G1). Copper loss dominates and is
    torque-driven even at standstill: P_cu = cal * c * tau^2 / tau_peak.
    The coefficient c (W per N m of joint class at peak torque) is seeded
    from the yaml and the single scalar `cal` is calibrated once against the
    battery/runtime anchor (worldmodel.calibrate_g1) — recorded, not hidden."""
    import numpy as np
    P_cu = cal * act["copper_coeff"] * tau ** 2 / act["peak_torque"]
    P_mech = np.abs(tau * w)
    P_gear = P_mech * 0.06                       # single-stage planetary ~94% (folded into drive_eff otherwise)
    P_elec = P_mech / act["drive_eff"] + P_cu
    return P_cu, P_gear, P_elec, None
