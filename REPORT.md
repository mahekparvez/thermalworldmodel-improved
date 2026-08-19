# Report — Robot Joint Failure World Model

What was built, what was trained on what, what passed, and — most
importantly — what these predictions can and cannot claim.

## 1. What the model is

A per-joint state-space model for the Unitree G1 (29-DOF humanoid), the
AgiBot X2 (Lingxi X2, compact humanoid), and the FANUC M-10iD/12 (6-axis
industrial arm):

- **State per joint**: `[T_winding, T_case, D_gearbox, D_bearing, D_winding,
  D_encoder]` — ALL 29 joints of the G1's official model (incl. 3-DOF waist
  and 3-DOF wrists), 23 on the X2 (its head/neck DOF carry no structural
  load and are omitted, stated), 6 on the FANUC; every load-bearing
  actuator covered.
- **Inputs**: robot, action (3 factory duties), payload (continuous slider,
  0–48 kg factory framing), ambient, **drive-current scale** (multiplies
  every joint's commanded current/torque at identical motion; copper heat
  goes with the square — gated), elapsed duty time.
- **Outputs**: per-joint torque/speed duty, electrical power and loss split,
  temperature trajectories (exact closed form), per-mode damage, and
  time-to-failure as a **distribution** (P10 / median / 63%).

Payload maps directly on the FANUC (values above 12 kg are overload
scenarios, allowed and priced); the G1 runs the same *relative* duty
(user kg ÷ 12 × its arm rating — 3 kg G1, ~2 kg X2) because a humanoid
cannot carry a 40 kg pallet load — the UI shows both numbers at all times. The G1 executes the
tasks as standing manipulation: crouch + weight-shift leg support, waist
slew, two-handed carry (locomotion is out of scope, stated).

## 2. Training story (the direct answer to "how is this trained")

Four layers, each on the strongest free data that exists for it:

0. **Motion → torque: MuJoCo physics simulation.** Per-joint torque/speed
   duties come from MuJoCo (3.11) inverse dynamics, not hand-derived lever
   arms. The G1 runs on DeepMind's official `mujoco_menagerie`
   `unitree_g1` model (Unitree's own masses/inertias/limits); the X2 on an
   authored MJCF built from AgiBot's open-source X1-URDF leg chain; the
   FANUC on an authored MJCF from datasheet geometry. The humanoids are
   solved as contact-consistent inverse dynamics: the choreography is
   prescribed in joint space (clamped to each model's own joint limits),
   `mj_inverse` gives the generalized forces, and the floating-base wrench
   is distributed onto four sole contact points per foot by a minimum-norm
   least-squares solve — base residual ~1e-13 N, payload affinity exactly
   0. Torque caches carry the source string and both residuals
   (`params/generated/mj_duty/`).
1. **Electricity → heat: trained on measured data.** The thermal core is the
   LPTN identified on 185 h of Paderborn PMSM test-bench measurements in this
   repo's previous stage — held-out validation 3.19 K MAE free-running over
   an hour. Those identified parameters are scaled per actuator by mass/area
   similarity. This is the only link of the chain where public measured data
   exists end-to-end, and it is the link this repo has actually validated
   against reality.
2. **Load + heat → failure: anchored to manufacturer-committed equations.**
   Nabtesco RV `6000 h·(N₀/Nm)·(T₀/Tm)^(10/3)`, Harmonic Drive
   `7000 h·(Tr/Tav)³·(Nr/Nav)`, ISO 281 bearings, IEC 60034 winding
   Arrhenius (halves per +10 K), grease rule (halves per +15 K over 70 °C).
   Gates reproduce each law exactly at its rated point. Scatter is **fitted
   on measured data**: Weibull β = 1.73, MLE over 17 FEMTO-ST PRONOSTIA
   bearings physically run to failure.
3. **Neural surrogates: distilled from the physics, free and local.** One
   MLP per robot (6→64→64→3J, numpy, CPU; the G1 net has 87 outputs for its
   29 joints) trained on domain-randomized physics rollouts. **Held-out** —
   payload 18–30 kg and ambient >38 °C never seen in training: winding MAE
   G1 **0.45 K** / life error ~5%; X2 **0.24 K** / ~2%; FANUC **0.71 K** /
   ~15%.
4. **The G1's structural data is measured**: joint effort/velocity limits,
   ranges, link masses and segment lengths come from Unitree's official
   URDF/MJCF (via `mujoco_menagerie`); the electrical total is pinned to
   the battery/runtime anchor (~430 Wh / ~2 h ⇒ ~215 W). Joint copper
   losses stay at their motor-physics seed — the anchor gap (what the real
   robot spends on walking and continuous balance stabilization, which the
   smooth manipulation choreography does not) is booked as a recorded
   balance/locomotion overhead (G1 130 W, X2 168 W), **not** as joint
   heat. Recorded in params/generated/calibration.json.

Stated plainly: the surrogate's held-out score measures distillation
quality, not truth. Truth-tracking lives in the anchors (measured Paderborn
fit, measured FEMTO lifetimes, datasheet totals) and in the gates that pin
the model to them. Chaining anchored links with physics is the best
available substitute for the run-to-failure robot dataset that does not
publicly exist — it is an engineering-grade predictor, not a validated
measurement of these two robots dying.

## 3. Gates — 48/48 pass (`tests/test_gates.py`)

| Gate | Checks | Result |
|---|---|---|
| Analytical thermal | closed form vs brute-force integration (<1e-3 K), settles to algebraic steady state, energy balance to 1e-9 W, second law | PASS |
| Physics consistency | payload-linearity exact, temperature/life monotone in payload, cycle ≪ thermal time constants, Miner damage D(L)=1 | PASS |
| Anchors (falsifiable) | RV law = 6000 h at rated point; 2× torque = 2^(10/3) life cost; HD law = 7000 h; IEC halving; power-mean vs hand calc; FEMTO β = 1.73 from 17 bearings; FANUC reference duty = 1 kW ±1.5%; G1 reference duty = battery anchor ±5%; G1 joint limits = official URDF (knee 139 / hip 88 / arm 25 N·m); **no G1 joint above its URDF effort limit at rated-class MuJoCo duty**; drive current ×1.5 ⇒ copper heat ×2.25 exactly; G1 left/right duty symmetric; X2 battery anchor (~250 W) ±5%, actuator classes = X1-URDF proxy values, 33.8 kg datasheet mass, left/right symmetric; Paderborn anchor wired in; J2 winding in the 60–110 °C class-F band at rated duty; **gearbox-first failure inside the 30k–80k h field band at rated duty** | PASS |

The last two are the reality-plausibility gates: the model was *not* tuned
to them — rated torques and thermal parameters came from the static load
analysis and scaling laws, and the band membership emerged.

## 4. Headline results (24/7 duty, 25 °C ambient)

| Robot | Action (payload) | Hottest winding | First failure | Median | P10 |
|---|---|---|---|---|---|
| M-10iD/12 | cartons 10 kg | J3 85 °C | J3 gearbox | 107,581 h (12.3 y) | 36,209 h |
| M-10iD/12 | belt 25 kg (2.1× rated) | J3 178 °C → **trips** | J3 gearbox | 1,973 h | 664 h |
| M-10iD/12 | palletize 40 kg (3.3× rated) | J3 206 °C → **trips** | J3 gearbox | 971 h | 327 h |
| Unitree G1 | cartons → 2.5 kg | waist pitch 64 °C | waist-pitch gearbox | 4,326 h (5.9 mo) | 1,456 h |
| Unitree G1 | belt → 6.25 kg (2.1× arm rating) | waist pitch 125 °C → **trips** | waist-pitch gearbox | 273 h | 92 h |
| Unitree G1 | palletize → 10 kg (3.3×) | waist pitch 241 °C → **trips** | waist-pitch gearbox | 69 h | 23 h |
| AgiBot X2 | cartons → 1.67 kg | shoulder 29 °C | shoulder gearbox | 98,452 h (11.2 y) | 33,137 h |
| AgiBot X2 | belt → 4.17 kg | shoulder 31 °C | shoulder gearbox | 59,326 h (6.8 y) | 19,968 h |
| AgiBot X2 | palletize → 6.67 kg | shoulder 41 °C | shoulder gearbox | 11,556 h (1.3 y) | 3,889 h |

Reading these correctly:

- **The gearbox dies first almost everywhere** — not assumed; it emerges from
  the catalog exponents. At rated duty the median lands inside the
  30k–80k h field experience band (67,436 h at the gate's rated-class
  point).
- **Overload is priced by the 10/3 law**: 2× torque ≈ 10× shorter gearbox
  life. The 25/40 kg duties on a 12 kg robot are deliberate overload
  scenarios and the model treats them as such (over-torque flags, thermal
  trips, collapsed life).
- **"Trips" means thermally infeasible as a continuous duty**: a real
  controller cuts torque at the protection limit. The model reports
  time-to-trip and accumulates damage at the capped temperature.
- **Completing the joint set changed the G1's failure story — honestly.**
  With all 29 official joints modeled, the waist-pitch actuator emerges as
  the G1's weakest link: a 35 N·m-class joint that carries the entire
  upper body's gravity moment plus the payload's forward lever arm — the
  MuJoCo inverse dynamics puts ~14 N·m RMS through it at the carton duty
  (114% of its continuous class), against ~10 N·m standing torque in each
  ankle (CoP ahead of the ankle axis, same as a standing human). Lumbar
  actuators being the first casualty of repetitive box-lifting is exactly
  what the ergonomics of the task suggests.
- **The X2's signature is its arms**: with ~20 N·m arm joints (ESTIMATED —
  unpublished) against 120 N·m legs, the shoulder gear train is first to
  die at every duty. Its legs, geared lower and slower than the G1's
  (X1-URDF proxy), coast. If AgiBot's real arm rating is higher, these
  lives scale up by the cube-law — the ESTIMATED range brackets it.
- **Failure time is a band, not a date**: identical measured bearings under
  identical load differed 3.2–10.7×. Quoting only the median would
  misrepresent the physics; the UI always shows P10 → median → 63%.

## 5. Integrity of the construction

- **No circular training.** The surrogate is *labeled* as a distillation;
  the physics itself is never fitted to its own output. The only duty-level
  calibrations are one number per robot, each against a published total —
  FANUC controller overhead vs the datasheet 1 kW, humanoid
  balance/locomotion overhead vs the battery/runtime anchor (copper
  coefficients stay at their motor-physics seeds) — all recorded in
  `params/generated/calibration.json`.
- **Provenance is enforced, not aspirational.** The loader refuses ESTIMATED
  values without ranges, values outside their own ranges, and unknown tags.
- **Payload linearity is exact** (τ = base + m·per-kg), so the UI slider is
  the model, not an interpolation.
- **JS = Python.** The console re-implements the closed-form physics; a
  cross-check run agreed within 2% (residual = exported 60-point cycle
  subsampling).
- **Errors found by gates during the build**, kept per repo tradition: the
  first electrical calibration scheme was circular (scaled copper loss to
  hit the 1 kW anchor — a 13.6× fudge); replaced by datasheet-anchored
  losses + overhead calibration. The bearing law initially omitted the ISO
  281 speed term; the "gearbox-first in field band" gate caught it. In the
  MuJoCo round: the authored FANUC MJCF initially compiled with MuJoCo's
  default degree units, turning radian joint ranges into ±1.5° limits whose
  constraint forces produced 10⁶ N·m "torques" (caught by the effort-limit
  gate; fixed with `angle="radian"`); the same phantom-constraint failure
  mode reappeared on the G1 when a deep-crouch target exceeded the official
  model's −0.87 rad ankle range — fixed by clamping the choreography to
  each model's own joint limits and excluding constraint forces from the
  inverse solve. A closed-loop PD standing controller was tried first and
  abandoned as non-deterministic (fell over, railed at effort limits);
  replaced by contact-consistent inverse dynamics with an exact
  minimum-norm ground-reaction solve. Rendering the exported skeleton
  frames then exposed a FANUC posture bug the torque magnitudes alone had
  hidden: the nominal-pose mapping assumed q=0 points the arm up, but the
  authored MJCF's q=0 is horizontal (+x, positive pitch down), so the arm
  had been simulated pointing forward-DOWN through the floor. Fixed
  (q2 = −a2), re-simulated, recalibrated, all 48 gates re-passed — and the
  belt/palletize overload duties now correctly trip thermal protection.

## 6. Limitations, in order of how much they matter

1. **The failure link is unvalidated against these robots.** The exponents
   are manufacturer-committed; the *reference life* for the G1's planetary
   gear train (5000 h [1500–15000] at continuous torque) is ESTIMATED —
   Unitree publishes nothing. Absolute G1 lives could be off ~3× either
   way; trends and orderings are robust.
2. **FANUC internals are estimated within datasheet constraints** (per-joint
   ratings, mass split, efficiencies). The 1 kW and 145 kg anchors constrain
   sums, not the split.
2b. **The X2 is the most proxied robot in the model**: no public X2 URDF —
   leg geometry, motor positions and actuator classes come from AgiBot's
   open-source X1 URDF (capped at the X2's published 120 N·m), the mass
   split is a documented proxy, arm classes ESTIMATED.
   Its absolute numbers deserve the widest error bars of the three; the
   structural story (arm-limited, leg-lazy) is robust to the ranges.
3. **The MuJoCo layer is inverse dynamics over a prescribed choreography,
   not learned motion.** Full multibody gravity, inertia and Coriolis
   coupling are in (that is what `mj_inverse` computes), but the motion
   itself is a scripted crouch/lift/waist/sway cycle, not motion-captured
   or RL-derived factory work; impacts and grasp transients are not
   modeled. The ground-reaction distribution is the minimum-norm solve
   over eight sole points — a real controller's CoP policy would differ in
   detail. Locomotion is not simulated — the humanoids work standing; the
   battery-anchor gap that walking/balancing would consume is booked as
   the recorded balance overhead, not priced per joint.
4. **Thermal scaling across 3 orders of magnitude** (52 kW machine → 25 N·m
   wrist joints) rests on similarity laws. The G1's QDD thermal resistances
   and copper coefficient are the least-anchored numbers; the battery
   anchor constrains their sum, not their split across joints.
5. **Duty cycles are representative, not measured** — cycle rates carry
   ranges; life scales roughly linearly with cycle rate.
6. **Damage is linear (Miner)** — no wear-in/wear-out shape, no
   vibration-based degradation staging. β from bearings is applied to all
   mechanical modes.
7. **Encoder failure is a constant hazard floor**, which is why lightly
   loaded FANUC wrist joints show "encoder" as first mode — electronics
   dominate when mechanics are unloaded. The MTBF is ESTIMATED.

## 7. What would most improve this

1. Log a real G1's joint telemetry (unitree_sdk2 exposes per-joint
   temperature and current) — one standing session would calibrate the QDD
   thermal split for free, exactly as the retired SO-101 stage did for
   servos.
2. A gear-life bench test of one Unitree knee/arm actuator would pin the
   planetary L_ref, the single most uncertain number.
3. Any M-10-class maintenance log (joint replacement hours vs duty) would
   test the industrial predictions at their weakest point.
4. Vibration features (the unused FEMTO channels) would enable degradation
   *staging* — warning signs as observations, not thresholds.
