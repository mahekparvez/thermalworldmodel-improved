# Report — Robot Joint Failure World Model

What was built, what was trained on what, what passed, and — most
importantly — what these predictions can and cannot claim.

## 1. What the model is

A per-joint state-space model for the SO-101 and FANUC M-10iD/12:

- **State per joint**: `[T_winding, T_case, D_gearbox, D_bearing, D_winding,
  D_brush|D_encoder]` — 6 joints per robot, every actuator covered.
- **Inputs**: robot, action (3 factory duties), payload (continuous slider,
  0–48 kg factory framing), ambient, elapsed duty time.
- **Outputs**: per-joint torque/speed duty, electrical power and loss split,
  temperature trajectories (exact closed form), per-mode damage, and
  time-to-failure as a **distribution** (P10 / median / 63%).

Payload maps directly on the FANUC (values above 12 kg are overload
scenarios, allowed and priced); the SO-101 runs the same *relative* duty
(user kg ÷ 12 × 0.4 kg rated) because a 0.6 kg desk arm cannot hold cartons —
the UI shows both numbers at all times.

## 2. Training story (the direct answer to "how is this trained")

Three layers, each on the strongest free data that exists for it:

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
3. **Neural surrogate: distilled from the physics, free and local.** A
   5842-parameter MLP (7→64→64→18, numpy, CPU) trained on domain-randomized
   physics rollouts (260 configs × 16 log-spaced horizons, 36 s–20,000 h).
   **Held-out** — payload 18–30 kg and ambient >38 °C never seen in
   training: winding **MAE 1.23 K**, case 1.22 K, life error **~12%**
   (log10 MAE 0.050).

Stated plainly: the surrogate's held-out score measures distillation
quality, not truth. Truth-tracking lives in the anchors (measured Paderborn
fit, measured FEMTO lifetimes, datasheet totals) and in the gates that pin
the model to them. Chaining anchored links with physics is the best
available substitute for the run-to-failure robot dataset that does not
publicly exist — it is an engineering-grade predictor, not a validated
measurement of these two robots dying.

## 3. Gates — 36/36 pass (`tests/test_gates.py`)

| Gate | Checks | Result |
|---|---|---|
| Analytical thermal | closed form vs brute-force integration (<1e-3 K), settles to algebraic steady state, energy balance to 1e-9 W, second law | PASS |
| Physics consistency | payload-linearity exact, temperature/life monotone in payload, cycle ≪ thermal time constants, Miner damage D(L)=1 | PASS |
| Anchors (falsifiable) | RV law = 6000 h at rated point; 2× torque = 2^(10/3) life cost; HD law = 7000 h; IEC halving; power-mean vs hand calc; FEMTO β = 1.73 from 17 bearings; FANUC reference duty = 1 kW ±1.5%; SO-101 masses = URDF sum; Paderborn anchor wired in; J2 winding in the 60–110 °C class-F band at rated duty; **gearbox-first failure inside the 30k–80k h field band at rated duty** | PASS |

The last two are the reality-plausibility gates: the model was *not* tuned
to them — rated torques and thermal parameters came from the static load
analysis and scaling laws, and the band membership emerged.

## 4. Headline results (24/7 duty, 25 °C ambient)

| Robot | Action (payload) | Hottest winding | First failure | Median | P10 |
|---|---|---|---|---|---|
| M-10iD/12 | cartons 10 kg | J3 100 °C | J3 gearbox | 55,916 h (6.4 y) | 18,820 h |
| M-10iD/12 | belt 25 kg (2.1× rated) | J3 204 °C → **trips** | J3 gearbox | 1,936 h | 652 h |
| M-10iD/12 | palletize 40 kg (3.3× rated) | J3 233 °C → **trips** | J3 gearbox | 851 h | 286 h |
| SO-101 | cartons → 0.33 kg | shoulder 167 °C → **trips** | shoulder gearbox | 824 h | 277 h |
| SO-101 | belt → 0.83 kg | shoulder — | shoulder gearbox | 90 h | 30 h |
| SO-101 | palletize → 1.33 kg | shoulder — | shoulder gearbox | 26 h | 9 h |

Reading these correctly:

- **The gearbox dies first almost everywhere** — not assumed; it emerges from
  the catalog exponents. At rated duty the median lands mid-band of the
  30k–80k h field experience.
- **Overload is priced by the 10/3 law**: 2× torque ≈ 10× shorter gearbox
  life. The 25/40 kg duties on a 12 kg robot are deliberate overload
  scenarios and the model treats them as such (over-torque flags, thermal
  trips, collapsed life).
- **"Trips" means thermally infeasible as a continuous duty**: a real
  controller cuts torque at the protection limit (70 °C servo / 155 °C
  class F). The model reports time-to-trip and accumulates damage at the
  capped temperature — it does not pretend a 500 °C winding.
- **The SO-101 shoulder is the honest bottleneck**: holding an extended arm
  plus payload burns I²R continuously; at 100% duty it cannot stay under its
  own 70 °C protection at any meaningful payload. Real desk arms live
  because duty cycles rest. The per-episode heating curve in the HEAT tab is
  the actionable output for SO-101 users.
- **Failure time is a band, not a date**: identical measured bearings under
  identical load differed 3.2–10.7×. Quoting only the median would
  misrepresent the physics; the UI always shows P10 → median → 63%.

## 5. Integrity of the construction

- **No circular training.** The surrogate is *labeled* as a distillation;
  the physics itself is never fitted to its own output. The only duty-level
  calibration is the FANUC controller overhead (one number, solved against
  the datasheet 1 kW, recorded in `params/generated/calibration.json`).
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
  281 speed term; the "gearbox-first in field band" gate caught it.

## 6. Limitations, in order of how much they matter

1. **The failure link is unvalidated against these robots.** The exponents
   are manufacturer-committed; the *reference lives* for the SO-101 gear
   train (1500 h [300–5000]) and brushes are ESTIMATED. Absolute SO-101
   lives could be off ~3× either way; trends and orderings are robust.
2. **FANUC internals are estimated within datasheet constraints** (per-joint
   ratings, mass split, efficiencies). The 1 kW and 145 kg anchors constrain
   sums, not the split.
3. **Planar-lumped dynamics**, not full RNEA — FANUC publishes no inertia
   tensors. Gravity-dominated lift torques are captured; dynamic coupling
   at high speed is underestimated. Same direction of error for both robots.
4. **Thermal scaling across 3 orders of magnitude** (52 kW → 32 W) rests on
   similarity laws; the SO-101 end is measurable for free
   (`so101_calibrate.py`) and should be.
5. **Duty cycles are representative, not measured** — cycle rates carry
   ranges; life scales roughly linearly with cycle rate.
6. **Damage is linear (Miner)** — no wear-in/wear-out shape, no
   vibration-based degradation staging. β from bearings is applied to all
   mechanical modes.
7. **Encoder failure is a constant hazard floor**, which is why lightly
   loaded FANUC wrist joints show "encoder" as first mode — electronics
   dominate when mechanics are unloaded. The MTBF is ESTIMATED.

## 7. What would most improve this

1. Run `so101_calibrate.py` on a real arm (free) — replaces the weakest
   thermal estimates with measurements and would immediately test the
   holding-duty predictions.
2. A gear-life bench test of one STS3215 (a weekend, <$50) would pin L_ref,
   the single most uncertain number.
3. Any M-10-class maintenance log (joint replacement hours vs duty) would
   test the industrial predictions at their weakest point.
4. Vibration features (the unused FEMTO channels) would enable degradation
   *staging* — warning signs as observations, not thresholds.
