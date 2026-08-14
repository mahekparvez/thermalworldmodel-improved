"""Train the neural surrogate world model.

What is trained, on what, and why — stated in full because the repo's core
discipline is knowing what a metric can and cannot claim:

  * The TEACHER is the physics world model, whose thermal core descends from
    the measured Paderborn identification and whose failure laws are the
    manufacturer catalog equations plus the measured FEMTO Weibull scatter.
  * The SURROGATE is a small MLP trained on domain-randomised rollouts of the
    teacher: random robot, action, payload (0-48 kg user-framed), ambient
    (10-45 C), and time (36 s - 20 000 h, log-spaced).
  * Training is free and local (numpy, CPU, no external services).
  * Held-out validation: payloads in the 18-30 kg band AND ambients above
    38 C are excluded from training and used only for evaluation, so the
    reported error is interpolation/extrapolation error, not memorisation.

Honesty note (this matters): the surrogate is a DISTILLATION of the physics,
so its held-out error measures how well it learned the physics — it cannot
prove the physics right. The measured anchors (Paderborn thermal fit, FEMTO
lifetimes, datasheet totals) are what tie the physics to reality; the gates
in tests/test_gates.py are where those anchors bite. The one free upgrade
path to *more* reality is logging a real SO-101's own temperature telemetry
(src/so101_calibrate.py) and re-running this script.

Inputs  (7): [is_fanuc, action_onehot(3), payload/48, (ambient-25)/20, (log10(t_h)+2)/6]
Outputs (18): per joint (6): [ (T_w(t)-amb)/150, (T_c(t)-amb)/150, log10(L_med_h)/6 ]

Run: PYTHONPATH=src python src/train_surrogate.py
Writes params/generated/surrogate.json (weights + validation metrics).
"""
from __future__ import annotations

import json
import os

import numpy as np

import worldmodel
from worldmodel import GEN_DIR

RNG = np.random.default_rng(11)
ACTIONS = ["carton_pick_place", "belt_transfer", "palletize_heavy"]
ROBOTS = ["so101", "fanuc_m10id12"]
T_GRID_H = np.geomspace(0.01, 20000.0, 16)


def make_dataset():
    """Physics evaluations over randomized configs. Returns X, Y, holdout mask."""
    X, Y, hold = [], [], []
    n_cfg = 260
    for k in range(n_cfg):
        rk = ROBOTS[k % 2]
        ak = ACTIONS[(k // 2) % 3]
        payload = float(RNG.uniform(0.5, 48.0))
        ambient = float(RNG.uniform(10.0, 45.0))
        held = (18.0 <= payload <= 30.0) or (ambient > 38.0)
        r = worldmodel.evaluate(rk, ak, payload, ambient, T_GRID_H)
        a_1h = ACTIONS.index(ak)
        for ti, th in enumerate(T_GRID_H):
            x = np.zeros(7)
            x[0] = 1.0 if rk == "fanuc_m10id12" else 0.0
            x[1 + a_1h] = 1.0
            x[4] = payload / 48.0
            x[5] = (ambient - 25.0) / 20.0
            x[6] = (np.log10(th) + 2.0) / 6.0
            y = np.zeros(18)
            for ji, j in enumerate(r["joints"]):
                y[ji * 3 + 0] = (j["T_winding_t"][ti] - ambient) / 150.0
                y[ji * 3 + 1] = (j["T_case_t"][ti] - ambient) / 150.0
                y[ji * 3 + 2] = np.log10(max(j["life_median_h"], 1.0)) / 6.0
            X.append(x); Y.append(y); hold.append(held)
    return np.array(X), np.array(Y), np.array(hold)


class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1]))
                  for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]

    def forward(self, X):
        acts = [X]
        h = X
        for i in range(len(self.W) - 1):
            h = np.tanh(h @ self.W[i] + self.b[i])
            acts.append(h)
        out = h @ self.W[-1] + self.b[-1]
        acts.append(out)
        return out, acts

    def backward(self, acts, dOut):
        gW, gb = [], []
        d = dOut
        for i in reversed(range(len(self.W))):
            gW.insert(0, acts[i].T @ d / len(d))
            gb.insert(0, d.mean(axis=0))
            if i > 0:
                d = (d @ self.W[i].T) * (1 - acts[i] ** 2)
        return gW, gb


def train():
    print("generating physics dataset (260 configs x 16 horizons)...")
    X, Y, hold = make_dataset()
    Xtr, Ytr = X[~hold], Y[~hold]
    Xte, Yte = X[hold], Y[hold]
    print(f"train {len(Xtr)} rows, held-out {len(Xte)} rows")
    net = MLP([7, 64, 64, 18], RNG)
    # Adam
    mW = [np.zeros_like(w) for w in net.W]; vW = [np.zeros_like(w) for w in net.W]
    mb = [np.zeros_like(b) for b in net.b]; vb = [np.zeros_like(b) for b in net.b]
    lr, b1, b2, eps = 3e-3, 0.9, 0.999, 1e-8
    n_epochs, batch = 1200, 256
    step = 0
    for ep in range(n_epochs):
        idx = RNG.permutation(len(Xtr))
        for s in range(0, len(Xtr), batch):
            bi = idx[s:s + batch]
            out, acts = net.forward(Xtr[bi])
            err = out - Ytr[bi]
            gW, gb = net.backward(acts, 2 * err)
            step += 1
            for i in range(len(net.W)):
                mW[i] = b1 * mW[i] + (1 - b1) * gW[i]; vW[i] = b2 * vW[i] + (1 - b2) * gW[i] ** 2
                mb[i] = b1 * mb[i] + (1 - b1) * gb[i]; vb[i] = b2 * vb[i] + (1 - b2) * gb[i] ** 2
                net.W[i] -= lr * (mW[i] / (1 - b1 ** step)) / (np.sqrt(vW[i] / (1 - b2 ** step)) + eps)
                net.b[i] -= lr * (mb[i] / (1 - b1 ** step)) / (np.sqrt(vb[i] / (1 - b2 ** step)) + eps)
        if ep == 700:
            lr = 1e-3
        if (ep + 1) % 300 == 0:
            tr_mse = float(np.mean((net.forward(Xtr)[0] - Ytr) ** 2))
            te_mse = float(np.mean((net.forward(Xte)[0] - Yte) ** 2))
            print(f"epoch {ep+1}: train mse {tr_mse:.5f}, held-out mse {te_mse:.5f}")

    # physical-unit validation on held-out
    pred = net.forward(Xte)[0]
    temp_mae_K = float(np.mean(np.abs((pred[:, 0::3] - Yte[:, 0::3]) * 150.0)))
    case_mae_K = float(np.mean(np.abs((pred[:, 1::3] - Yte[:, 1::3]) * 150.0)))
    life_mae_dec = float(np.mean(np.abs((pred[:, 2::3] - Yte[:, 2::3]) * 6.0)))
    metrics = {
        "heldout_rows": int(len(Xte)),
        "heldout_winding_mae_K": round(temp_mae_K, 3),
        "heldout_case_mae_K": round(case_mae_K, 3),
        "heldout_life_mae_log10": round(life_mae_dec, 4),
        "heldout_life_typical_pct_err": round(100 * (10 ** life_mae_dec - 1), 1),
        "heldout_definition": "payload 18-30 kg OR ambient > 38 C — never seen in training",
        "teacher": "physics world model (Paderborn-anchored thermal + catalog failure laws + FEMTO Weibull)",
        "caveat": "distillation error only; reality-anchoring lives in the gates and anchors, not here",
    }
    print(metrics)
    n_params = sum(w.size for w in net.W) + sum(b.size for b in net.b)
    out = {
        "arch": [7, 64, 64, 18], "activation": "tanh", "n_params": int(n_params),
        "input_spec": "[is_fanuc, onehot3 action, payload/48, (ambient-25)/20, (log10(t_h)+2)/6]",
        "output_spec": "per joint: [(Tw-amb)/150, (Tc-amb)/150, log10(life_med_h)/6]",
        "actions": ACTIONS, "robots": ROBOTS,
        "metrics": metrics,
        "W": [w.tolist() for w in net.W], "b": [b.tolist() for b in net.b],
    }
    os.makedirs(GEN_DIR, exist_ok=True)
    with open(os.path.join(GEN_DIR, "surrogate.json"), "w") as f:
        json.dump(out, f)
    print(f"wrote surrogate.json ({n_params} params)")
    return metrics


if __name__ == "__main__":
    train()
