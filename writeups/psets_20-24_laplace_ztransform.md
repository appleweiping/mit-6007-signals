# Problem Sets 20–24 — Laplace & z-Transforms

Covers HW20 (The Laplace Transform), HW21 (Continuous-Time Second-Order
Systems), HW22 (The z-Transform), HW23 (Mapping CT Filters to DT Filters), HW24
(Butterworth Filters).

Numerical backing: `src/ss/laplace.py`, `src/ss/ztransform.py`,
`tests/test_laplace_z.py`, `demos/08–09`.

---

## 1. The Laplace transform & the ROC (HW20)

`X(s) = ∫ x(t) e^{−st} dt` generalises the CTFT (`s = jω`) to complex `s`, which
lets it represent growing signals and expose stability. The **region of
convergence** matters: `e^{−at}u(t)` and `−e^{−at}u(−t)` share the algebraic
form `1/(s+a)` but have ROCs `Re{s} > −a` and `Re{s} < −a` respectively. A causal
system is **BIBO stable iff its ROC includes the jω axis**, i.e. all poles lie
in the open left-half plane. `is_stable` checks exactly this:
`[1,3,2]` (poles −1,−2) → stable; `[1,−1,2]` (RHP) → unstable; `[1,0,4]` (poles
`±2j` on the axis) → not stable (`test_stability_classification`).

## 2. Second-order systems (HW21)

**Problem.** For `H(s) = ω_n² / (s² + 2ζω_n s + ω_n²)` find the poles and the
step-response overshoot and peak time (underdamped, `0 < ζ < 1`).

**Solution.** Poles: `s = −ζω_n ± jω_n√(1−ζ²)` (verified to `1e-9` in
`test_second_order_poles`). The step response is
```
y(t) = 1 − e^{−ζω_n t}/√(1−ζ²) · sin(ω_d t + φ),  ω_d = ω_n√(1−ζ²), φ = arccos ζ,
```
whose first peak and overshoot are
```
t_peak = π / ω_d,          M_p = exp(−πζ/√(1−ζ²)).
```
Simulating the step response and measuring these against the formulas:

| ζ | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
|---|---|---|---|---|---|
| overshoot (measured / theory) | 0.729/0.729 | 0.527/0.527 | 0.372/0.372 | 0.163/0.163 | 0.046/0.046 |
| t_peak (measured / theory) | 1.578/1.579 | 1.602/1.603 | 1.646/1.647 | 1.814/1.814 | 2.200/2.200 |

Max overshoot error `9e-7`, max peak-time error `9e-4` (grid-limited). As `ζ→0`
the poles approach the `jω` axis (radius `ω_n`) and the ringing grows; as `ζ→1`
they merge on the real axis (critically damped, no overshoot).
(`test_step_overshoot_matches_theory`, `demos/08`.)

## 3. The z-transform & DT stability (HW22)

`X(z) = Σ_n x[n] z^{−n}` is the DT analogue. The unit circle `z = e^{jΩ}` plays
the role of the `jω` axis, so a causal DT system is **stable iff all poles lie
strictly inside the unit circle**. `is_stable_z` checks this: a pole at `z = 1.5`
(`den = 1 − 1.5z^{−1}`) → unstable; `z = 0.5` → stable
(`test_unstable_z_system_detected`). The geometric sequence `a^n u[n]` has
`X(z) = 1/(1 − a z^{−1})`, ROC `|z| > |a|`, stable iff `|a| < 1`.

## 4. Mapping CT filters to DT filters (HW23)

**Bilinear transform.** Substituting `s = (2/T)(z−1)/(z+1)` maps the entire `jω`
axis onto the unit circle, so a stable analog filter always maps to a stable
digital one. The price is **frequency warping**: an analog cutoff `ω_c` lands at
digital frequency
```
f' = (f_s/π)·arctan(ω_c/(2 f_s)).
```
We map a 4th-order analog Butterworth (`f_s = 10 Hz`) and confirm (i) all digital
poles are inside the unit circle (max radius **0.80**), and (ii) the digital
−3 dB frequency **0.9692 Hz** matches the pre-warp prediction **0.9689 Hz** to
`3e-4 Hz` (`test_bilinear_preserves_stability`, `demos/09`).

**Impulse invariance** (the alternative) matches `h_d[n] = T·h_c(nT)` and
preserves the frequency *shape* in the low band but aliases, so it is unsuitable
for high-pass designs — the reason bilinear is the default.

## 5. Butterworth filters (HW24)

**Problem.** Derive/verify the maximally-flat magnitude response.

**Solution.** The order-`N` Butterworth low-pass is defined by
```
|H(jω)|² = 1 / (1 + (ω/ω_c)^{2N}),
```
which is maximally flat at `ω = 0` (its first `2N−1` derivatives vanish there)
and is exactly `−3 dB` (`|H|² = 1/2`) at `ω = ω_c` for every `N`. The scipy
analog prototype matches this closed form to `1e-15`, and `|H(jω_c)|² = 0.5010`
at the cutoff (`test_butterworth_magnitude_squared`,
`test_butterworth_minus3db_at_cutoff`, `demos/09`). Higher `N` gives a sharper
roll-off (`−20N dB/decade`) at the cost of more poles arranged on a semicircle
of radius `ω_c` in the left-half plane.

---

### Verification summary

| Result | Where | Measured |
|---|---|---|
| 2nd-order poles `−ζω_n ± jω_d` | `test_second_order_poles` | 1e-9 |
| Overshoot & peak-time vs theory | `test_step_overshoot_matches_theory` | 9e-7 / 9e-4 |
| CT & DT stability classification | `test_stability_classification`, `test_unstable_z...` | correct |
| Butterworth `|H|²` closed form | `test_butterworth_magnitude_squared` | 1e-15 |
| −3 dB at cutoff | `test_butterworth_minus3db_at_cutoff` | 0.5010 |
| Bilinear preserves stability + cutoff | `test_bilinear_preserves_stability` | max|pole| 0.80, 3e-4 Hz |
