# Problem Sets 1–6 — Signals, LTI Systems & Convolution

Covers HW01 (Introduction), HW02–HW03 (Signals and Systems I/II), HW04
(Convolution), HW05 (Properties of LTI systems), HW06 (Systems represented by
differential/difference equations).

These are worked solutions to a representative set of problems in the scope of
the RES.6-007 problem sets. Each quantitative result is checked numerically by
`src/ss/convolution.py` and `tests/test_convolution.py`.

---

## 1. Transformations of the independent variable (HW02)

**Problem.** Given `x(t)` supported on `0 ≤ t ≤ 2`, sketch `x(1 − t)` and
`x(2t + 1)`.

**Solution.** Time reversal + shift: `x(1 − t) = x(−(t − 1))` is `x(t)`
reflected about `t = 0` and then shifted right by 1, giving support
`−1 ≤ t ≤ 1`. For `x(2t + 1)`, first shift: `x(t + 1)` moves support to
`−1 ≤ t ≤ 1`; then compress by 2: support becomes `−1 ≤ t ≤ 1/2`. The general
rule for `x(at + b)`: the point originally at `t = τ` moves to `t = (τ − b)/a`.

## 2. Energy and power signals (HW02)

**Problem.** Classify `x(t) = e^{−2t} u(t)` and `x(t) = cos(ω₀ t)`.

**Solution.**
- `E = ∫₀^∞ e^{−4t} dt = 1/4 < ∞`, and `P = lim_{T→∞} (1/2T)·(1/4) = 0`. It is an
  **energy signal**.
- `cos(ω₀t)`: `E = ∞`; `P = lim (1/2T)∫_{−T}^{T} cos²(ω₀t) dt = 1/2`. It is a
  **power signal** with average power `1/2`.

## 3. System properties (HW03)

**Problem.** For each system decide linearity, time-invariance, causality,
stability: (a) `y(t) = t·x(t)`, (b) `y[n] = x[n]·x[n−1]`, (c) `y[n] = x[−n]`.

**Solution.**
- **(a)** Linear (superposition holds); **time-varying** (the explicit `t`);
  causal; BIBO **unstable** (the gain `t` grows without bound).
- **(b)** **Nonlinear** (product of inputs); time-invariant; causal; stable
  (`|y| ≤ (max|x|)²`).
- **(c)** Linear; **time-varying**; **non-causal** (output at `n` depends on
  `x[−n]`, a future sample for `n < 0`); stable.

## 4. Convolution — the central computation (HW04)

The output of an LTI system is `y = x ∗ h`, with

```
(x ∗ h)[n] = Σ_k x[k] h[n − k],     (x ∗ h)(t) = ∫ x(τ) h(t − τ) dτ.
```

**Problem 4a (DT).** `x[n] = a^n u[n]`, `h[n] = b^n u[n]`, `a ≠ b`. Find `y[n]`.

**Solution.** For `n ≥ 0`,
```
y[n] = Σ_{k=0}^{n} a^k b^{n−k} = b^n Σ_{k=0}^{n} (a/b)^k
     = b^n · (1 − (a/b)^{n+1})/(1 − a/b)
     = (a^{n+1} − b^{n+1})/(a − b).
```
Verified in `test_geometric_convolution_closed_form` (a=0.8, b=0.5) to 1e-10.

**Problem 4b (CT).** Convolve two unit-height rectangular pulses of width 1.

**Solution.** The convolution of two identical width-`T` pulses is a triangle
of base `2T` and height `T`. For unit pulses (T=1): a triangle peaking at 1 at
`t = 1`, support `(0, 2)`. `demos/01_convolution_lti.py` reproduces this
numerically with peak `0.999` and max error `1e-3` (limited by the grid `dt`).

## 5. Properties of LTI systems (HW05)

**Problem.** An LTI system has step response `s(t) = (1 − e^{−at}) u(t)`. Find
its impulse response and its response to `x(t) = e^{−bt}u(t)`.

**Solution.** `h(t) = ds/dt = a e^{−at} u(t)` (note this is *not* normalised to
unit area unless divided by `a`; here `∫h = 1`). Cascade/parallel identities:
for LTI systems in series the impulse responses convolve, in parallel they add.
The one-sided-exponential system with `h(t)=e^{−at}u(t)` has step response
`(1 − e^{−at})/a`, verified in `test_exp_system_step_response` for
`a ∈ {0.5, 0.9, 1.5}`.

**Impulse is the identity.** `x ∗ δ = x` — checked in `test_impulse_is_identity`.
**Commutativity** `x ∗ h = h ∗ x` — checked in `test_convolution_commutes`.

## 6. Systems from difference equations (HW06)

**Problem.** Find the impulse response of `y[n] − 0.7 y[n−1] + 0.1 y[n−2] =
x[n] + 0.4 x[n−1]` at initial rest.

**Solution.** The homogeneous roots solve `z² − 0.7z + 0.1 = 0 ⇒ z = 0.5, 0.2`,
so `h[n] = (A·0.5^n + B·0.2^n) u[n]` plus the feed-forward term. Rather than
solve for `A, B` by hand, we compute `h[n]` by the direct recursion in
`impulse_response_from_diffeq` and confirm it equals `scipy.signal.lfilter`'s
impulse response to machine precision (`test_diffeq_impulse_response_matches_lfilter`,
max error 0.0). Because both roots are inside the unit circle the system is
BIBO **stable** and `h[n] → 0`.

---

### Verification summary

| Result | Where | Measured |
|---|---|---|
| DT convolution = direct sum | `test_dt_convolution_matches_numpy` | max err 2.7e-15 |
| Geometric conv closed form | `test_geometric_convolution_closed_form` | < 1e-10 |
| rect ∗ rect = triangle | `demos/01` | peak 0.999, err 1e-3 |
| Diff-eq impulse resp = lfilter | `test_diffeq_impulse...` | err 0.0 |
| Exp-system step `(1−e^{−at})/a` | `test_exp_system_step_response` | err < 5e-3 |
