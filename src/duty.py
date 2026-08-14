"""Duty-cycle generator: action spec -> per-joint trajectories over one cycle.

Each phase moves a subset of joints through trapezoidal profiles
(accel - cruise - decel, 25/50/25 split by time) sized as fractions of the
joint's datasheet range and speed. Output is a uniform time grid over one
cycle with theta, omega, alpha per joint plus a loaded mask.
"""
from __future__ import annotations

import numpy as np

N_GRID = 240  # points per cycle


def _trapezoid(sweep_rad: float, t_phase: float, n: int):
    """Symmetric trapezoidal move over t_phase seconds; returns th, w, a arrays
    relative to phase start. 25% accel, 50% cruise, 25% decel by time."""
    t = np.linspace(0.0, t_phase, n, endpoint=False)
    ta = 0.25 * t_phase
    tc = 0.50 * t_phase
    # peak speed such that area = sweep: v*(tc + ta) = sweep
    v = sweep_rad / (tc + ta)
    a = v / ta if ta > 0 else 0.0
    th = np.empty(n); w = np.empty(n); al = np.empty(n)
    for i, ti in enumerate(t):
        if ti < ta:
            al[i] = a; w[i] = a * ti; th[i] = 0.5 * a * ti**2
        elif ti < ta + tc:
            al[i] = 0.0; w[i] = v; th[i] = 0.5 * a * ta**2 + v * (ti - ta)
        else:
            td = ti - ta - tc
            al[i] = -a; w[i] = v - a * td
            th[i] = 0.5 * a * ta**2 + v * tc + v * td - 0.5 * a * td**2
    return th, w, al


def build_cycle(action: dict, joints: list[str], ranges_rad: dict, speeds_rad: dict):
    """Returns dict with t (s), theta/omega/alpha [n, J], loaded [n], cycle_s."""
    cpm = float(action["cycles_per_min"]["value"]) if isinstance(action["cycles_per_min"], dict) else float(action["cycles_per_min"])
    cycle_s = 60.0 / cpm
    nJ = len(joints)
    t = np.linspace(0.0, cycle_s, N_GRID, endpoint=False)
    theta = np.zeros((N_GRID, nJ)); omega = np.zeros((N_GRID, nJ)); alpha = np.zeros((N_GRID, nJ))
    loaded = np.zeros(N_GRID, dtype=bool)
    pos = np.zeros(nJ)  # running joint position (rad, relative to nominal posture)
    i0 = 0
    for ph in action["phases"]:
        n = max(2, int(round(float(ph["duration_frac"]) * N_GRID)))
        n = min(n, N_GRID - i0)
        if n <= 0:
            break
        t_phase = n / N_GRID * cycle_s
        if ph.get("loaded"):
            loaded[i0:i0 + n] = True
        moves = ph.get("moves", {})
        # direction: alternate out/return — return phases named 'return' go back
        sign = -1.0 if ph["name"] in ("return",) else 1.0
        for j, jn in enumerate(joints):
            if jn in moves:
                # sweep fractions apply to the usable task arc, not the full
                # datasheet range: lift joints work within ~90 deg around the
                # posture; slew/roll joints within ~180 deg. Without this cap a
                # joint like FANUC J3 (455 deg range) would sweep absurd arcs.
                arc = min(ranges_rad[jn], 1.571 if j in (1, 2, 3) else 3.142)
                sweep = float(moves[jn]) * arc * sign
                # speed_frac caps the sweep if it can't be done in time
                vmax = float(ph.get("speed_frac", 0.5)) * speeds_rad[jn]
                max_sweep = vmax * 0.75 * t_phase  # trapezoid mean/peak = 0.75
                if abs(sweep) > max_sweep:
                    sweep = np.sign(sweep) * max_sweep
                th, w, al = _trapezoid(abs(sweep), t_phase, n)
                s = np.sign(sweep)
                theta[i0:i0 + n, j] = pos[j] + s * th
                omega[i0:i0 + n, j] = s * w
                alpha[i0:i0 + n, j] = s * al
                pos[j] += sweep if False else s * abs(sweep)
            else:
                theta[i0:i0 + n, j] = pos[j]
        i0 += n
    if i0 < N_GRID:  # pad tail as hold at final posture
        theta[i0:] = theta[i0 - 1]
    # close the loop: any residual drift is removed by subtracting a linear ramp
    drift = theta[-1] - theta[0]
    ramp = np.linspace(0.0, 1.0, N_GRID)[:, None]
    theta -= ramp * drift[None, :]
    return {"t": t, "theta": theta, "omega": omega, "alpha": alpha,
            "loaded": loaded, "cycle_s": cycle_s, "joints": joints}
