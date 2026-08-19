# Data sources — what is real, what is derived, what is estimated

Every number in this model belongs to one of these classes. The loader
(`src/provenance.py`) enforces the tags; nothing enters the model as a bare
unexplained value. This file is the audit trail.

## 1. Measured datasets (can falsify the model)

### Paderborn LEA PMSM temperature dataset — the electricity→heat anchor
- **What**: 185 h / 1,330,816 rows of real PMSM test-bench measurements at
  2 Hz: currents, voltages, speed, and thermocouple temperatures for stator
  winding, tooth, yoke and permanent magnet.
- **Where**: [Kaggle: electric-motor-temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature),
  Paderborn University LEA lab (Wallscheid, Kirchgässner, Böcker; peer-reviewed
  in IEEE Trans. Energy Conversion / Power Electronics).
- **How used**: the previous stage of this repo identified a 4-node lumped
  thermal network on 55 fit profiles and validated it free-running on 14
  held-out profiles: **3.19 K MAE (LPTN) / 3.11 K (TNN)**. The identified
  parameters (`params/anchors/paderborn/identified.json`) anchor the
  per-actuator thermal networks here: FANUC motor R/C values are scaled from
  them by mass/area similarity (`src/robots.py`).
- **Limit**: one 52 kW-class machine; scaling to 2 kW joint motors and 32 W
  servos is physics, not measurement.

### FEMTO-ST PRONOSTIA run-to-failure bearings — the failure-scatter anchor
- **What**: 17 deep-groove ball bearings physically run to failure on the
  PRONOSTIA rig (IEEE PHM 2012 challenge) under three load/speed conditions
  (1800 rpm/4000 N, 1650/4200, 1500/5000).
- **Where**: [github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset](https://github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset);
  Nectoux et al., *PRONOSTIA: An experimental platform for bearings
  accelerated degradation tests*, IEEE PHM 2012.
- **How used**: lifetimes extracted as (number of 10-second acquisition files
  per bearing) — e.g. Bearing1_1 = 2803 files = 7.79 h. Weibull shape
  **β = 1.73** fitted by MLE on lifetimes normalised per condition
  (`params/anchors/femto_pronostia.json`). This β spreads every deterministic
  life prediction into the P10/median/63% band the UI shows. Measured spread
  under identical conditions: **3.2–10.7× max/min** — failure time is a
  distribution, and that claim here is measured, not assumed.
- **Limit**: bearing scatter is used as the scatter for all mechanical modes;
  gearbox-specific scatter data does not exist publicly.

## 2. Official CAD / URDF (measured geometry & mass)

### Unitree G1 — unitreerobotics/unitree_ros (official URDF)
- `robots/g1_description/g1_29dof.urdf` (fetched 2026-08-19; masses/lengths
  cross-checked against the earlier g1_23dof clone).
- ALL 29 revolute joints with Unitree's own limits: knee 139 N·m / 20 rad/s,
  hip & waist-yaw 88 / 32, waist-roll/pitch & ankle 35 / 30,
  shoulder-elbow-wrist-roll 25 / 37, wrist-pitch/yaw 5 / 22.
  (DeepMind's menagerie MJCF pads some actuator forceranges above these —
  hip_roll 139, ankle 50; the URDF values are the rating authority here.)
- Link masses sum to 34.1 kg (datasheet: "about 35 kg" incl. battery);
  per-group: leg 7.19 kg each, torso+head+pelvis 13.6 kg, arm 3.05 kg each.
- Segment lengths by chain walk: thigh 0.30, shin 0.30 (exact), torso 0.29,
  upper arm 0.203, elbow→wrist 0.100 m.
- Datasheet cross-checks (unitree.com/g1, dealer sheets): 1.32 m, 35 kg,
  9000 mAh battery, ~2 h runtime, 3 kg max arm payload.

### AgiBot X2 — datasheet + open-source X1 actuator proxy
- X2 datasheet (launch coverage, 2025-03: TechNode/newsfile/dealer sheets):
  1.30 m, 33.8 kg, 28 DOF, peak joint torque 120 N·m, 500 Wh swappable
  battery, ~2 h runtime ⇒ **~250 W electrical anchor** (gated).
- Actuator classes from [AgibotTech/agibot_x1_train](https://github.com/AgibotTech/agibot_x1_train)
  `resources/robots/x1/urdf/x1.urdf` (AgiBot's own open-source humanoid,
  same PowerFlow actuator family): hip pitch/roll & knee 150 N·m @ 8 rad/s,
  hip yaw 50 @ 24, ankle 80 @ 10 — X2 leg classes are these capped at the
  X2's published 120 N·m peak. Tagged `ACTUATOR_PROXY`.
- Geometry & mass split: G1 measured chain scaled by height ratio and G1
  URDF mass proportions onto the 33.8 kg total — `GEOMETRY_PROXY`; AgiBot
  publishes no X2 URDF. Arm joint classes ESTIMATED (~20 N·m [12–30]).
- Layout note: 28 DOF datasheet; the 23 load-bearing joints are modeled,
  head/neck omitted (no structural load) — stated in the yaml, UI, REPORT.

### FANUC — ROS-Industrial M-10iA URDF as geometry proxy
- FANUC publishes no M-10iD/12 link drawings or URDF. The
  [ros-industrial/fanuc](https://github.com/ros-industrial/fanuc)
  `fanuc_m10ia_support` package provides the closest published sibling:
  reach 1420 mm vs 1441 mm (−1.5%). Joint offsets: base 0.450, shoulder
  offset 0.150, upper arm 0.600, elbow 0.200, forearm 0.640, wrist 0.100 m.
- Tagged `GEOMETRY_PROXY` — a documented approximation, not a claim.

## 2b. MuJoCo simulation layer (`src/mjsim.py`)

Torque/speed duties are computed by MuJoCo 3.11 inverse dynamics, cached in
`params/generated/mj_duty/` with source strings and residuals:

- **Unitree G1**: DeepMind's official
  [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  `unitree_g1` model (29-DOF `g1.xml` + `scene.xml`), converted by
  DeepMind from Unitree's own URDF — masses, inertias, joint limits are
  Unitree's numbers.
- **AgiBot X2**: authored MJCF assembled from the X1-URDF leg chain
  parameters above (AgiBot publishes no X2 model) — labeled as such in the
  cache and the UI.
- **FANUC**: authored MJCF from the provenance geometry/masses.
- **Method**: the factory choreography is prescribed in joint space
  (clamped to each model's own joint ranges), differentiated periodically;
  `mj_inverse` (contacts and limit constraints excluded from the solve)
  gives generalized forces; the floating-base wrench is distributed onto
  four sole contact points per foot by a minimum-norm least-squares solve
  and subtracted from the joint rows. Recorded per cache: base residual
  (~1e-13 N) and payload-affinity residual (exactly 0 — rigid-body
  dynamics is affine in an attached point mass, and the pipeline exploits
  it: τ(t) = τ_base + m·τ_perkg).
- **Official simulator page** (`web/simulate.html`): DeepMind's own
  `mujoco/wasm/demo_app` (Apache-2.0), hosted with this project's scenes.
  The G1 scene is the verbatim `mujoco_menagerie/unitree_g1` model —
  `g1.xml`, `scene.xml` and all 51 STL meshes copied untouched into
  `web/menagerie/unitree_g1/` (BSD-3-Clause, meshes © Unitree Robotics) —
  loaded through MuJoCo's virtual file system and stepped with `mj_step`.
- **Live in-browser engine**: the web console runs MuJoCo itself —
  DeepMind's official [`@mujoco/mujoco`](https://www.npmjs.com/package/@mujoco/mujoco)
  3.11.0 WebAssembly bindings (vendored in `web/vendor/`) — loading a
  mesh-free re-emission of the menagerie G1 (`params/generated/
  g1_primitive.xml`, bodies/joints/inertials verbatim; FK asserted
  identical to <1e-9 m by `src/gen_g1_primitive.py`) plus the authored
  X2/FANUC MJCFs, and driving them through the same choreography with
  `mj_forward` each frame. Where WASM cannot load, the console replays
  per-frame world poses exported from the same models
  (`params/generated/mj_skel/`). Either way the on-screen skeleton is the
  simulated one, not an illustration. Motor markers are placed by the URDF
  joint-frame positions and expose their provenance on hover.
- **Battery-anchor reconciliation**: the humanoid duties are stationary
  manipulation; the published ~2 h runtimes also cover walking, balance
  stabilization and compute. Joint copper losses therefore stay at their
  motor-physics seeds and the anchor gap is recorded as a
  balance/locomotion overhead (G1 130 W, X2 168 W) in
  `params/generated/calibration.json` — not distributed into joint heat.

## 3. Manufacturer datasheets (published commitments)

### FANUC M-10iD/12 ([datasheet](https://www.fanucamerica.com/docs/default-source/fanuc-robot-datasheets-new/flyer-m-10id-12-en.pdf), [product page](https://www.fanucamerica.com/products/robot/m-10id-12))
| Quantity | Value |
|---|---|
| Payload / reach / repeatability | 12 kg / 1441 mm / ±0.02 mm |
| Mass | 145 kg |
| Axis speeds J1–J6 | 260 / 240 / 260 / 430 / 450 / 720 °/s |
| Axis ranges J1–J6 | 340 / 235 / 455 / 380 / 360 / 900 ° |
| Wrist allowable moments J4–J6 | 26 / 26 / 11 N·m |
| Wrist allowable inertia J4–J6 | 0.90 / 0.90 / 0.30 kg·m² |
| Average power consumption | 1 kW — **hard electrical anchor**, verified by a gate |

### Unitree G1 ([product page](https://www.unitree.com/g1/), dealer spec sheets)
| Quantity | Value |
|---|---|
| Height / mass | 1.32 m / ~35 kg |
| DOF | 23 (this config; up to 43 with hands) |
| Arm payload | 3 kg max |
| Battery / runtime | 9000 mAh (≈430 Wh) / ~2 h ⇒ **~215 W average — hard electrical anchor**, verified by a gate |
| Joint telemetry | per-joint temperature/current via unitree_sdk2 (the free calibration path) |

## 4. Manufacturer engineering laws (`CATALOG_LAW`)
- **Nabtesco RV** (cycloidal, FANUC main axes): rated life **6000 h** at rated
  torque/speed; `L = K·(N₀/Nm)·(T₀/Tm)^(10/3)` with cubic-mean torque
  averaging — [catalog](https://precision.nabtesco.com/en/products/detail/RV-N).
- **Harmonic Drive** (strain-wave, wrist-class): wave-generator **L10 =
  7000 h**; `L = 7000·(Tr/Tav)³·(Nr/Nav)` —
  [engineering data](https://www.harmonicdrive.net/_hd/content/documents/reducer_catalog.pdf).
- **ISO 281** bearings: `L10h ∝ (1/n)·(C/P)³`.
- **IEC 60034 / Arrhenius** windings: 20,000 h at class temperature, life
  halves per +10 K.
- **Grease rule**: life halves per +15 K above ~70 °C.
- **ISO 6336-derived** gear pitting slope for the G1's planetary train:
  contact stress ∝ √T, endurance slope ≈6.6 in stress ⇒ life ∝ T^−3.3.

## 5. ESTIMATED (bracketed, unfitted — the honest gaps)
Every one carries a `plausible_range` in the YAML and is displayed as
uncertainty, not knowledge:
- FANUC per-joint motor ratings/masses, link-mass split of the 145 kg total,
  reducer efficiencies, controller overhead (solved against the 1 kW anchor
  and recorded in `params/generated/calibration.json`).
- G1 QDD motor constants, thermal resistances, and the planetary gear-life
  reference **L_ref = 5000 h [1500–15000]** — the single weakest number in
  the model. Unitree publishes torque limits, not lifetimes.
- Duty-cycle rates (cycles/min) for the three factory actions.

## What was searched for and does NOT publicly exist
Stated so nobody assumes otherwise:
- Per-joint electricity/heat/failure logs for FANUC robots (ZDT fleet data is
  proprietary).
- Run-to-failure campaigns for any industrial 6-axis robot or humanoid.
- Unitree G1 per-joint motor constants, gear ratios, or life ratings.
- FANUC per-joint motor/reducer models and ratings.
Synthetic "robot predictive maintenance" datasets circulating on data portals
were rejected on principle: training on another model's output is the
circularity this repo exists to avoid.
