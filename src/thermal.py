"""Per-actuator two-node LPTN: winding -> case -> ambient.

Structure is the Paderborn-validated network collapsed to the two nodes an
actuator-in-an-arm exposes. The FANUC motor parameters are scaled from the
measured-data-identified Paderborn values (see robots.py); the SO-101 values
are physics-derived and replaceable by measurement (so101_calibrate.py).

    C_w dT_w/dt = P_w - (T_w - T_c)/R_wc
    C_c dT_c/dt = P_c + (T_w - T_c)/R_wc - (T_c - T_amb)/R_ca

Solved in closed form: for constant average powers the response is a sum of
two exponentials with time constants from the 2x2 system's eigenvalues.
Cycle-average powers are used (cycle time << both time constants; verified in
tests/test_gates.py by comparing against within-cycle stepping).
"""
from __future__ import annotations

import numpy as np


def steady_state(act: dict, P_w: float, P_c: float, T_amb: float):
    T_c = T_amb + (P_w + P_c) * act["R_ca"]
    T_w = T_c + P_w * act["R_wc"]
    return T_w, T_c


def system_matrices(act: dict):
    Cw, Cc, Rwc, Rca = act["C_w"], act["C_c"], act["R_wc"], act["R_ca"]
    A = np.array([[-1.0 / (Cw * Rwc), 1.0 / (Cw * Rwc)],
                  [1.0 / (Cc * Rwc), -(1.0 / (Cc * Rwc) + 1.0 / (Cc * Rca))]])
    return A


def transient(act: dict, P_w: float, P_c: float, T_amb: float, t: np.ndarray):
    """Exact temperatures at times t (s), starting from ambient at t=0."""
    A = system_matrices(act)
    Tss = np.array(steady_state(act, P_w, P_c, T_amb))
    lam, V = np.linalg.eig(A)
    x0 = np.array([T_amb, T_amb]) - Tss
    c = np.linalg.solve(V, x0)
    out = np.empty((len(t), 2))
    for i, ti in enumerate(t):
        out[i] = Tss + (V @ (c * np.exp(lam * ti))).real
    return out  # [:,0] winding, [:,1] case


def time_constants(act: dict):
    lam = np.linalg.eigvals(system_matrices(act))
    return sorted((-1.0 / lam).real)  # fast, slow (s)
