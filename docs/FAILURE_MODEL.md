# Failure model — how a joint dies, and how that is computed

The user-facing definition this model was specified against:

> A joint "dies" when it can no longer move accurately or at all: gearbox
> failure (most common — backlash or seizing), bearing failure (grinding,
> vibration, drift), motor burnout (overheating kills the windings), encoder
> failure (loses position). Warning signs come first; gearboxes typically go
> first, after 30,000–80,000 h depending on load and duty.

The model reproduces each element of that taxonomy from published law + the
duty physics, rather than hard-coding the conclusion.

## Chain

```
action + payload ──► inverse dynamics ──► per-joint τ(t), ω(t)  (payload-linear)
                                            │
              ┌─────────────────────────────┤
              ▼                             ▼
   electrical model                 catalog life laws
   I²R copper loss (winding)        cubic-mean torque per law exponent
   gear/iron loss (case)            speed ratios per catalog method
              │                             │
              ▼                             │
   2-node thermal network ──► T_winding, T_case ──► Arrhenius / grease
   (Paderborn-anchored)                     │        acceleration
              │                             ▼
              └────────────► per-mode damage rates (Miner) ─► competing risks
                                            │
                                            ▼
                     Weibull spread (β = 1.73, measured, FEMTO)
                     → P10 / median / 63% time-to-failure per joint
```

## Per-mode laws

| Mode | Law | Anchor |
|---|---|---|
| Gearbox (RV, FANUC J1–J3) | `L = 6000 h · (N₀/Nm) · (T₀/Tm)^(10/3) / g(T)` | Nabtesco catalog |
| Gearbox (wrist, FANUC J4–J6) | `L = 7000 h · (Tr/Tav)³ · (Nr/Nav) / g(T)` | Harmonic Drive catalog |
| Gearbox (G1 QDD planetary) | `L = L_ref · (T_cont/Tm)^3.3 / g(T)` | ISO 6336-derived slope; L_ref ESTIMATED |
| Bearings | `L10h = L_ref · (N_ref/N) · (T_ref/Tm₃)³ / g(T)` | ISO 281 |
| Winding | `L = 20000 h · 2^((T_class − T_w)/10)` | IEC 60034 + Arrhenius |
| Encoder | constant hazard (MTBF 200 kh FANUC / 150 kh G1) | ESTIMATED electronics floor |

`g(T) = 2^(max(0, T_case − 70)/15)` — grease life halves per 15 K above 70 °C.
`Tm` is the **power-mean torque with the law's own exponent** over the duty
cycle (the catalog averaging method), so brief peaks cost what the
manufacturers say they cost. Speed ratios are capped at 50× so a near-static
joint doesn't earn unbounded hours.

## Temperature coupling (electricity → heat → failure)

Copper loss enters the winding node — including while **holding** (τ ≠ 0,
ω = 0). This matters most for the G1: quasi-direct-drive joints have no
self-locking reduction, so merely standing in a crouch burns copper in the
hips and knees continuously — the physics behind humanoids running warm at
standstill. Gear and iron losses enter the case node. The 2-node network is solved
in closed form (exact two-exponential response; gates verify it against
brute-force integration to <1e-3 K).

Heat then accelerates failure twice:
1. **Winding** — Arrhenius on `T_winding` (halves per 10 K).
2. **Gearbox & bearings** — grease acceleration on `T_case` (halves per 15 K
   above 70 °C).

If steady temperature exceeds the protection/alarm limit (70 °C servo
torque-cut; 155 °C class-F), the duty is flagged **thermally infeasible**
with the time-to-trip; damage is accumulated at the capped temperature — a
real controller never lets the fantasy temperature happen, so neither does
the damage model.

## Damage, death, and warning signs

Miner's rule per mode: `D_m(t) = t / L_m(duty, T)`. Competing risks combine
modes (`1/L_total = Σ 1/L_m`); a joint is **DEAD** at `D = 1` for any mode —
gearbox backlash/seizure, bearing grinding, winding burnout. **Wear warning**
(precision loss, noise — the documented pre-failure signs) is flagged at
`D = 0.7` of the leading mechanical mode.

## Scatter — why the answer is a band

The 17 FEMTO bearings, identical units under identical load, spanned
**3.2–10.7×** in life. Weibull β = 1.73 fitted on those measured lifetimes
spreads each deterministic L10-style life:

- `η = L10 / (−ln 0.9)^(1/β)`, median `= η(ln 2)^(1/β)` ≈ 2.9 × L10.
- The UI shows **P10 → median → 63%**. Planning maintenance means the P10;
  quoting a single "death date" would be a lie the data explicitly refutes.

## Thermal scaling from the Paderborn anchor

Joint motors on both robots: copper mass fraction 0.119 (measured on the
Paderborn machine), `C_w = m_cu·385`, `C_case = (m − m_cu)·460`,
`R_wc = 0.045 K/W · (m/30.2 kg)^(−2/3)` (identified value, area-scaled),
`R_case→ambient = 1/(h_eff·A)` with `A ∝ m^(2/3)` (h_eff 25 W/m²K FANUC
casting; 30 W/m²K and a wider area coefficient for G1 QDD modules, whose
whole housing is the heatsink — both ESTIMATED). G1 motor masses scale with
the URDF effort limit (~14 g per N·m, bracketed by the URDF link masses).

## What would falsify / improve this

1. **Log a real G1** (free): unitree_sdk2 exposes per-joint temperature and
   current; one standing session plus one carry session would calibrate the
   QDD thermal split and copper coefficient directly.
2. A torque-transducer measurement of any joint would test the MuJoCo
   inverse-dynamics duties directly.
3. Any maintenance log with joint-replacement hours for an M-10-class robot
   would test the life predictions at their weakest point — absolute level
   (the exponents are manufacturer-committed; the reference lives are the
   uncertain part).
