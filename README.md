# Robot Joint Failure World Model

A world model that predicts, **per joint / per actuator**, how electricity
becomes heat and how heat plus load becomes failure — for two robots at
opposite ends of the spectrum:

- **SO-101** (TheRobotStudio / LeRobot open-source arm, 6× Feetech STS3215 servos)
- **FANUC M-10iD/12** (12 kg industrial 6-axis, RV + wrist precision reducers)

across three factory actions — **carrying cartons**, **belt-to-belt
transfer**, **heavy palletizing** — with payload, ambient, robot, action and
**elapsed time as user-slidable inputs** in an interactive console
(`web/index.html`).

> Every joint is modeled as: motor winding + case thermal nodes, gearbox,
> bearings, winding insulation, (brushes on the servo, encoder on the
> industrial), with competing-risk damage and measured failure scatter.
> A joint **dies** when damage reaches 100% for any mode — gearbox
> backlash/seizure first in almost every scenario, exactly as field
> experience says it should be.

## The honest data position

There is **no public dataset** of these robots' joints being metered and run
to death — FANUC's fleet data is proprietary and nobody destroys $40k robots
for open data. Anything claiming otherwise is synthetic. So this model
chains the three strongest public anchors that DO exist, and states the gap:

| Link | Anchor | Kind |
|---|---|---|
| electricity → heat | Paderborn PMSM dataset: 185 h measured; LPTN identified & validated in this repo (3.19 K MAE held-out, free-running) | **measured** |
| load/speed/temp → life | Nabtesco RV (6000 h, T^10/3), Harmonic Drive (7000 h, T³), ISO 281, IEC 60034 Arrhenius, grease rule | manufacturer-committed law |
| failure scatter | 17 FEMTO-ST PRONOSTIA bearings run to death → Weibull β = 1.73 (MLE) | **measured** |
| system totals | FANUC datasheet 1 kW average power; STS3215 datasheet; official URDF masses | datasheet / CAD |

Everything else is tagged `ESTIMATED` with a bracketed range, enforced at
load time — see [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for the full
audit and [`REPORT.md`](REPORT.md) for what the model can and cannot claim.

## Results at a glance (24/7 continuous duty, 25 °C)

| Robot | Action (payload) | Total elec | First failure | Median life | P10 |
|---|---|---|---|---|---|
| M-10iD/12 | cartons (10 kg) | 1000 W | J3 gearbox | **6.4 y** | 2.1 y |
| M-10iD/12 | belt transfer (25 kg — 2× overload) | 1110 W | J3 gearbox | 81 d | 27 d |
| M-10iD/12 | palletize (40 kg — 3.3× overload) | 1105 W | J3 gearbox | 35 d | 12 d |
| SO-101 | cartons (→0.33 kg proportional) | 11 W | shoulder gearbox | 34 d | 12 d |
| SO-101 | palletize (→1.33 kg) | 72 W | shoulder gearbox | 26 h | 9 h |

Rated-class duty lands the gearbox-first failure in the **30,000–80,000 h**
field-experience band; overload collapses life exactly as the catalog
T^(10/3) law prices it (2× torque ≈ 10× shorter gear life). The SO-101's
shoulder servo running hot and dying first — in days-to-weeks of *continuous*
duty — matches what LeRobot users observe; desk arms survive because they
rest between episodes.

## Run it

```bash
pip install numpy pyyaml
PYTHONPATH=src python tests/test_gates.py        # 36 validation gates
PYTHONPATH=src python src/train_surrogate.py     # trains the neural surrogate (CPU, ~3 min)
PYTHONPATH=src python src/export_web.py          # builds web/data.json
python -m http.server -d web 8000                # open http://localhost:8000
```

The console: pick robot / action / ambient, slide **payload** (with live
sustainable-payload and torque-limit annotations) and **elapsed duty time**
(1 min → 10 years), watch per-joint temperatures on the animated arm, and
read heat, damage, and time-to-failure per joint in the tabs. All physics
runs client-side in closed form; the trained surrogate and its held-out
metrics are in the MODEL tab.

## How the world model is trained

1. **Thermal core** — identified on measured Paderborn data (previous stage,
   kept in `params/anchors/paderborn/`), scaled per actuator by mass/area
   similarity.
2. **Failure core** — manufacturer catalog equations, reproduced *exactly* at
   their rated points by gate tests; scatter fitted on measured FEMTO
   lifetimes.
3. **Neural surrogate** (`params/generated/surrogate.json`, 5842 params) —
   trained free & locally on domain-randomized physics rollouts;
   **held-out** (payload/ambient bands never trained on): winding MAE
   **1.2 K**, life error **~12%**. It distills the physics; it cannot prove
   the physics — the anchors above do that work.
4. **Free path to more reality**: `src/so101_calibrate.py` logs a real
   SO-101's per-servo temperature/current telemetry over the serial bus and
   refits the servo thermal parameters — 40 minutes, zero cost.

## Repo map

```
params/robots/*.yaml         sourced parameters, provenance-tagged, loader-enforced
params/actions.yaml          the three factory duty cycles
params/anchors/paderborn/    measured thermal anchor (identified LPTN, splits, TNN result)
params/anchors/femto_pronostia.json  measured lifetimes + Weibull fit
params/generated/            calibration + trained surrogate (reproducible artifacts)
src/                         duty → dynamics → electrical → thermal → failure → world model
tests/test_gates.py          36 gates: analytical, physics, anchors
web/                         the console (self-contained: index.html + data.json)
docs/DATA_SOURCES.md         every number's provenance
docs/FAILURE_MODEL.md        the failure math, in full
docs/PHYSICS.md              motor thermal derivation (previous stage, still the basis)
REPORT.md                    claims, validation, and limitations — read this before trusting a number
```
