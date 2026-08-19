# Robot Joint Failure World Model

A world model that predicts, **per joint / per actuator**, how electricity
becomes heat and how heat plus load becomes failure — for three robots
spanning the factory:

- **Unitree G1** (29-DOF humanoid, quasi-direct-drive planetary joints —
  ALL 29 actuators of the official model: hips, knees, ankles, 3-DOF waist,
  shoulders, elbows, 3-DOF wrists)
- **AgiBot X2** (Lingxi X2, compact 28-DOF humanoid — its 23 load-bearing
  joints modeled, PowerFlow-family QDD actuators)
- **FANUC M-10iD/12** (12 kg industrial 6-axis, RV + wrist precision reducers)

across three factory actions — **carrying cartons**, **belt-to-belt
transfer**, **heavy palletizing** — with payload, ambient, **whole-robot
drive current**, robot, action and elapsed duty (0–60 min session window)
as slidable inputs in an interactive console (`web/index.html`). Torque
duties come from **MuJoCo physics simulation** (the G1 runs on DeepMind's
official `mujoco_menagerie` model — Unitree's own masses and limits).
Motor dots in the robot view sit where the URDFs put the actual modules
(the G1's hip-yaw motor is 46% down the thigh; the FANUC's J4 motor is at
the forearm root, not the wrist), and the current slider reports pack/line
amps, total heat output, and battery runtime.

> Every joint carries winding + case thermal nodes, gearbox, bearing,
> winding-insulation and encoder damage models with competing risks and
> measured failure scatter. A joint **dies** when any damage mode reaches
> 100% — gear backlash/seizure, bearing grinding, winding burnout.

## The honest data position

There is **no public dataset** of these robots' joints being metered and run
to death. Instead of training on a synthetic dataset pretending otherwise,
the model chains the strongest public anchors that exist and states the gap:

| Link | Anchor | Kind |
|---|---|---|
| electricity → heat | Paderborn PMSM dataset: 185 h measured; LPTN identified & validated in this repo (3.19 K MAE held-out, free-running) | **measured** |
| load/speed/temp → life | Nabtesco RV (6000 h, T^10/3), Harmonic Drive (7000 h, T³), ISO 281 bearings, IEC 60034 Arrhenius, grease rule | manufacturer-committed law |
| failure scatter | 17 FEMTO-ST PRONOSTIA bearings run to death → Weibull β = 1.73 (MLE) | **measured** |
| G1 structure | official Unitree URDF (g1_29dof) + DeepMind mujoco_menagerie: 29 joints, effort/velocity limits (knee 139, hip/waist-yaw 88, waist-r/p & ankle 35, arm 25, wrist-p/y 5 N·m), link masses (34.1 kg) | **measured (URDF)** |
| G1 electrical total | 9000 mAh ≈ 430 Wh battery / ~2 h runtime ⇒ ~215 W duty average | datasheet-derived |
| X2 actuator classes | AgiBot's open-source X1 URDF (same PowerFlow family: hip/knee 150→capped 120, hip-yaw 50, ankle 80 N·m), X2 datasheet 33.8 kg / 120 N·m peak / 500 Wh / ~2 h ⇒ ~250 W | datasheet + open-source proxy |
| FANUC | datasheet: 12 kg / 1441 mm / axis speeds / **1 kW average power** (enforced by a gate) | datasheet |

Everything else is tagged `ESTIMATED` with a bracketed range, enforced at
load time — see [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for the audit
and [`REPORT.md`](REPORT.md) for what the model can and cannot claim.

## Results at a glance (24/7 continuous duty, 25 °C)

| Robot | Action (payload) | Avg. power | First failure | Median life | P10 |
|---|---|---|---|---|---|
| M-10iD/12 | cartons (10 kg) | 1000 W | J3 gearbox | **12.3 y** | 4.1 y |
| M-10iD/12 | belt transfer (25 kg — 2× overload) | 1101 W → **trips** | J3 gearbox | 82 d | 28 d |
| M-10iD/12 | palletize (40 kg — 3.3× overload) | 1068 W → **trips** | J3 gearbox | 40 d | 14 d |
| Unitree G1 | cartons (→2.5 kg scaled) | 215 W | waist-pitch gearbox | **5.9 mo** | 2.0 mo |
| Unitree G1 | belt transfer (→6.25 kg, 2× arm rating) | 223 W → **trips** | waist-pitch gearbox | 11 d | 3.8 d |
| Unitree G1 | palletize (→10 kg, 3.3×) | 317 W → **trips** | waist-pitch gearbox | 2.9 d | 1.0 d |
| AgiBot X2 | cartons (→1.67 kg scaled) | 250 W | shoulder gearbox | **11.2 y** | 3.8 y |
| AgiBot X2 | belt transfer (→4.17 kg) | 235 W | shoulder gearbox | 6.8 y | 2.3 y |
| AgiBot X2 | palletize (→6.67 kg) | 266 W | shoulder gearbox | 1.3 y | 162 d |

The FANUC at rated-class duty lands gearbox-first in the **30,000–80,000 h**
field-experience band. The G1 story is different and honest: with all 29
official joints modeled, the 35 N·m-class **waist-pitch** actuator emerges
as the weakest link — it carries the whole upper body's gravity moment
plus the payload's forward lever arm (~14 N·m RMS at the carton duty,
114% of its continuous class), exactly where human lumbar injuries from
repetitive lifting concentrate. The ankles hold ~10 N·m each just standing
(CoP ahead of the ankle axis, like a human). The X2's lighter ~20 N·m arms
make its shoulders the bottleneck at every duty — a genuinely different
failure signature, driven by the actuator classes, not assumed. Overload
collapses life exactly as the T^(10/3)-class laws price it.

## The MuJoCo Simulator page

The console's **"▶ Run in MuJoCo Simulator"** button opens `web/simulate.html`
— DeepMind's **official MuJoCo WebAssembly demo application**
(`mujoco/wasm/demo_app`, Apache-2.0), hosted as-is with this project's robot
scenes. Nothing hand-drawn: physics is `mj_step`, rendering is MuJoCo's own
`mjv_updateScene` pipeline, and the levers are MuJoCo's own — run/pause,
reset, contact-point and inertia visualization, orbit camera. The Unitree G1
scene is the **verbatim `mujoco_menagerie` model with Unitree's official
meshes** (`web/menagerie/unitree_g1/`, untouched, BSD-3-Clause); the X2 and
FANUC scenes are this project's authored MJCFs, labeled as such — no public
MuJoCo model exists for either. Two small documented fixes were applied to
the demo app (transcribed to JS in `web/sim_app_src.js`): mesh rendering
from the model's own compiled buffers, and geom-identity mesh mapping.

## Run it

```bash
pip install numpy pyyaml
PYTHONPATH=src python tests/test_gates.py        # 48 validation gates
PYTHONPATH=src python src/train_surrogate.py     # trains all three surrogate nets (CPU, ~10 min)
PYTHONPATH=src python src/export_web.py          # builds web/data.json
python -m http.server -d web 8000                # open http://localhost:8000

# optional — regenerate the MuJoCo torque caches (pip install mujoco;
# needs the official mujoco_menagerie unitree_g1 model and AgiBot's
# agibot_x1_train URDF checked out, paths at the top of src/mjsim.py):
PYTHONPATH=src python src/mjsim.py
```

The console: pick robot / task / ambient, slide **payload** (live
sustainable-payload and torque-limit annotations) and **elapsed duty**.
The scope **runs MuJoCo live in your browser** — the official
`@mujoco/mujoco` 3.11 WebAssembly build (`web/vendor/`), loading the same
MJCF models the torque pipeline simulated (G1: menagerie bodies, joints
and inertials verbatim, mesh-free — FK asserted identical to <1e-9 m;
X2/FANUC: the authored MJCFs) and driving them through the same
choreography with `mj_forward` each frame. If WASM can't load, the scope
falls back to replaying recorded MuJoCo frames (`params/generated/
mj_skel/`); the badge in the corner says which mode is running. Motor dots
sit at the URDF module positions on an always-on-top overlay — **every
joint of every robot is visible and hoverable**: type, location, live
temperature, torque duty and median life. Tabs: per-joint table, motors,
heat curves, failure bands, CSV export, model provenance, specs. All
thermal/failure physics runs client-side in closed form.

## How the world model is trained

0. **Torque layer — MuJoCo physics simulation** (`src/mjsim.py`, caches in
   `params/generated/mj_duty/`): the G1 on DeepMind's official
   `mujoco_menagerie` model, the X2 on an authored MJCF from AgiBot's
   open-source X1 leg chain, the FANUC on an authored MJCF from datasheet
   geometry. Contact-consistent inverse dynamics: `mj_inverse` +
   minimum-norm ground-reaction solve over the sole contact points; base
   residual ~1e-13 N, payload affinity exactly 0, both recorded per cache.
1. **Thermal core** — identified on measured Paderborn data (kept in
   `params/anchors/paderborn/`), scaled per actuator by mass/area similarity.
2. **Failure core** — manufacturer catalog equations, reproduced exactly at
   their rated points by gates; scatter fitted on measured FEMTO lifetimes.
3. **Neural surrogates** (`params/generated/surrogate.json`, one net per
   robot) — trained free & locally on domain-randomized physics rollouts;
   held-out (payload/ambient bands never trained on): winding MAE
   **0.24–0.62 K**, life error **2–7%**. Distillation of the physics, and
   labeled as such — the anchors above do the truth-tracking.
4. **Calibration, recorded not hidden** (`params/generated/calibration.json`):
   FANUC controller overhead solved against the 1 kW datasheet average; each
   humanoid's battery/runtime anchor gap (walking + balance stabilization
   the stationary duty doesn't spend) booked as a recorded
   balance/locomotion overhead (G1 130 W, X2 168 W) — copper coefficients
   stay at their motor-physics seeds.

## Repo map

```
params/robots/*.yaml         sourced parameters, provenance-tagged, loader-enforced
params/actions.yaml          the three factory duty cycles
params/anchors/paderborn/    measured thermal anchor (identified LPTN, splits, TNN result)
params/anchors/femto_pronostia.json  measured lifetimes + Weibull fit
params/generated/            calibration + MuJoCo torque caches (mj_duty/) + trained surrogates
src/                         duty → MuJoCo inverse dynamics (mjsim) → electrical → thermal → failure → world model
tests/test_gates.py          48 gates: analytical, physics, anchors
web/                         the console (self-contained: index.html + data.json)
docs/DATA_SOURCES.md         every number's provenance
docs/FAILURE_MODEL.md        the failure math, in full
docs/PHYSICS.md              motor thermal derivation (previous stage, still the basis)
REPORT.md                    claims, validation, limitations — read before trusting a number
```
