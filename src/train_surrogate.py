"""Train the neural surrogate world model — one net per robot.

What is trained, on what, and why — stated in full because the repo's core
discipline is knowing what a metric can and cannot claim:

  * The TEACHER is the physics world model, whose thermal core descends from
    the measured Paderborn identification and whose failure laws are the
    manufacturer catalog equations plus the measured FEMTO Weibull scatter.
  * The SURROGATES are small MLPs (one per robot — the G1 has 23 joints, the
    FANUC 6, so output width differs) trained on domain-randomised rollouts
    of the teacher: random action, payload (0-48 kg factory framing), ambient
    (10-45 C), and time (36 s - 20 000 h, log-spaced).
  * Training is free and local (numpy, CPU, no external services).
  * Held-out validation: payloads in the 18-30 kg band AND ambients above
    38 C are excluded from training and used only for evaluation, so the
    reported error is interpolation/extrapolation error, not memorisation.

Honesty note: a surrogate's held-out error measures how well it learned the
physics — it cannot prove the physics right. The measured anchors (Paderborn
thermal fit, FEMTO lifetimes, datasheet/battery totals) are what tie the
physics to reality; tests/test_gates.py is where those anchors bite.

Inputs  (6): [action_onehot(3), payload/48, (ambient-25)/20, (log10(t_h)+2)/6]
Outputs (3J): per joint: [ (T_w(t)-amb)/150, (T_c(t)-amb)/150, log10(L_med_h)/6 ]

Run: PYTHONPATH=src python src/train_surrogate.py
Writes params/generated/surrogate.json (weights + validation metrics).
"""
from __future__ import annotations

import json
import os

import numpy as np

import robots
import worldmodel
from worldmodel import GEN_DIR

RNG = np.random.default_rng(11)
ACTIONS = ["carton_pick_place", "belt_transfer", "palletize_heavy"]
ROBOTS = ["unitree_g1", "agibot_x2", "fanuc_m10id12"]
T_GRID_H = np.geomspace(0.01, 20000.0, 16)


def make_dataset(rk: str, n_cfg: int = 210):
    X, Y, hold = [], [], []
    nJ = len(robots.build(rk)["joints"])
    for k in range(n_cfg):
        ak = ACTIONS[k % 3]
        payload = float(RNG.uniform(0.5, 48.0))
        ambient = float(RNG.uniform(10.0, 45.0))
        held = (18.0 <= payload <= 30.0) or (ambient > 38.0)
        r = worldmodel.evaluate(rk, ak, payload, ambient, T_GRID_H)
        for ti, th in enumerate(T_GRID_H):
            x = np.zeros(6)
            x[ACTIONS.index(ak)] = 1.0
            x[3] = payload / 48.0
            x[4] = (ambient - 25.0) / 20.0
            x[5] = (np.log10(th) + 2.0) / 6.0
            y = np.zeros(3 * nJ)
            for ji, j in enumerate(r["joints"]):
                y[ji * 3 + 0] = (j["T_winding_t"][ti] - ambient) / 150.0
                y[ji * 3 + 1] = (j["T_case_t"][ti] - ambient) / 150.0
                y[ji * 3 + 2] = np.log10(max(j["life_median_h"], 1.0)) / 6.0
            X.append(x); Y.append(y); hold.append(held)
    return np.array(X), np.array(Y), np.array(hold)


class MLP:
    def __init__(self, sizes, rng):
        self.sizes = sizes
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


def train_one(rk: str):
    print(f"[{rk}] generating physics dataset...")
    X, Y, hold = make_dataset(rk)
    Xtr, Ytr = X[~hold], Y[~hold]
    Xte, Yte = X[hold], Y[hold]
    nJ = Y.shape[1] // 3
    print(f"[{rk}] train {len(Xtr)} rows, held-out {len(Xte)} rows, {nJ} joints")
    net = MLP([6, 64, 64, 3 * nJ], RNG)
    mW = [np.zeros_like(w) for w in net.W]; vW = [np.zeros_like(w) for w in net.W]
    mb = [np.zeros_like(b) for b in net.b]; vb = [np.zeros_like(b) for b in net.b]
    lr, b1, b2, eps = 3e-3, 0.9, 0.999, 1e-8
    n_epochs, batch = 1600, 256
    step = 0
    for ep in range(n_epochs):
        idx = RNG.permutation(len(Xtr))
        for s in range(0, len(Xtr), batch):
            bi = idx[s:s + batch]
            out, acts = net.forward(Xtr[bi])
            gW, gb = net.backward(acts, 2 * (out - Ytr[bi]))
            step += 1
            for i in range(len(net.W)):
                mW[i] = b1 * mW[i] + (1 - b1) * gW[i]; vW[i] = b2 * vW[i] + (1 - b2) * gW[i] ** 2
                mb[i] = b1 * mb[i] + (1 - b1) * gb[i]; vb[i] = b2 * vb[i] + (1 - b2) * gb[i] ** 2
                net.W[i] -= lr * (mW[i] / (1 - b1 ** step)) / (np.sqrt(vW[i] / (1 - b2 ** step)) + eps)
                net.b[i] -= lr * (mb[i] / (1 - b1 ** step)) / (np.sqrt(vb[i] / (1 - b2 ** step)) + eps)
        if ep == 900:
            lr = 1e-3
        if ep == 1300:
            lr = 4e-4
    pred = net.forward(Xte)[0]
    metrics = {
        "heldout_rows": int(len(Xte)),
        "heldout_winding_mae_K": round(float(np.mean(np.abs((pred[:, 0::3] - Yte[:, 0::3]) * 150.0))), 3),
        "heldout_case_mae_K": round(float(np.mean(np.abs((pred[:, 1::3] - Yte[:, 1::3]) * 150.0))), 3),
        "heldout_life_mae_log10": round(float(np.mean(np.abs((pred[:, 2::3] - Yte[:, 2::3]) * 6.0))), 4),
    }
    metrics["heldout_life_typical_pct_err"] = round(100 * (10 ** metrics["heldout_life_mae_log10"] - 1), 1)
    print(f"[{rk}] {metrics}")
    return {"arch": net.sizes, "activation": "tanh",
            "n_params": int(sum(w.size for w in net.W) + sum(b.size for b in net.b)),
            "metrics": metrics,
            "W": [w.tolist() for w in net.W], "b": [b.tolist() for b in net.b]}


def train():
    out = {
        "input_spec": "[onehot3 action, payload/48, (ambient-25)/20, (log10(t_h)+2)/6]",
        "output_spec": "per joint: [(Tw-amb)/150, (Tc-amb)/150, log10(life_med_h)/6]",
        "actions": ACTIONS,
        "heldout_definition": "payload 18-30 kg OR ambient > 38 C — never seen in training",
        "teacher": "physics world model (Paderborn-anchored thermal + catalog failure laws + FEMTO Weibull)",
        "caveat": "distillation error only; reality-anchoring lives in the gates and anchors, not here",
        "nets": {rk: train_one(rk) for rk in ROBOTS},
    }
    os.makedirs(GEN_DIR, exist_ok=True)
    with open(os.path.join(GEN_DIR, "surrogate.json"), "w") as f:
        json.dump(out, f)
    print("wrote surrogate.json")


if __name__ == "__main__":
    train()
