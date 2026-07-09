# Problem Sets 25–26 — Feedback & the Inverted Pendulum

Covers HW25 (Feedback) and HW26 (Feedback Example: The Inverted Pendulum).

Numerical backing: `src/ss/feedback.py`, `tests/test_feedback.py`, `demos/10`.

---

## 1. The feedback interconnection (HW25)

A forward path `G(s)` with feedback `H(s)` has closed-loop transfer function
```
T(s) = G(s) / (1 + G(s) H(s)).
```
The roots of `1 + G(s)H(s) = 0` are the **closed-loop poles**; feedback *moves
the poles*, and that is its power — it can speed a system up, de-sensitise it to
plant variations, and, crucially, **stabilise an unstable plant**.

**Worked example.** `G(s) = K/(s+1)` with unity feedback:
```
T(s) = K/(s + 1 + K).
```
The open-loop pole at `s = −1` moves to `s = −(1+K)` — larger `K` gives a faster
response — while the DC gain is `K/(1+K) → 1`. Verified: for `K = 4` the pole is
at `−5` (`test_closed_loop_pole_placement`); for `K = 9` the DC gain is `0.9`
and denominator `s + 10` (`test_closed_loop_tf_first_order`).

**Sensitivity & disturbance rejection.** With loop gain `L = GH`, the closed-loop
sensitivity to plant changes is `1/(1+L)` and output disturbances are attenuated
by the same factor — the quantitative benefit of high loop gain, traded against
stability margin (the subject of the Nyquist/root-locus analysis in HW25).

## 2. The inverted pendulum (HW26)

**Model.** A mass `m` on a massless rod of length `L`, angle `θ` measured from
the *upward* vertical, torque input `τ`. Linearising `mL²θ̈ = mgL sinθ + τ`
about `θ = 0`:
```
mL² θ̈ = mgL θ + τ    ⟹    G(s) = θ/τ = 1/(mL² s² − mgL).
```

**Open-loop instability.** The poles are
```
s = ± √(g/L),
```
one of which is in the **right-half plane** — the pendulum falls. For
`m = 0.5, L = 0.8, g = 9.81` the poles are `±3.50`; the RHP pole is detected in
`test_pendulum_open_loop_has_rhp_pole`.

**PD stabilisation.** Apply `τ = −(K_p θ + K_d θ̇)`. The closed-loop dynamics
become
```
mL² θ̈ + K_d θ̇ + (K_p − mgL) θ = 0,
```
with characteristic polynomial `mL² s² + K_d s + (K_p − mgL)`. By the
Routh–Hurwitz condition for a quadratic, **both roots lie in the LHP iff**
```
K_p > mgL     and     K_d > 0.
```
`mgL ≈ 3.92` here, so `K_p = 12, K_d = 4` stabilises: the closed-loop poles move
to `−2.53` and `−9.97` (`test_pd_controller_stabilises_poles`). Choosing
`K_p = 1 < mgL` leaves a RHP pole — feedback alone is not enough, the gain must
be sufficient (`test_pd_controller_unstable_when_gain_too_low`).

**Time-domain confirmation.** Integrating the nonlinear-linearised state
equations from an initial tilt `θ₀ = 0.25 rad (≈14°)` with the PD law, the angle
returns to upright: `|θ(8 s)| < 1e-3 rad`, with a 2 % settling time of **1.66 s**
and no excursion beyond the initial tilt
(`test_pendulum_simulation_returns_to_upright`, `demos/10`). The phase portrait
spirals into the origin — the visual signature of an asymptotically stable
equilibrium created entirely by feedback.

---

### Verification summary

| Result | Where | Measured |
|---|---|---|
| `T = G/(1+GH)` first-order | `test_closed_loop_tf_first_order` | den `s+10`, DC 0.9 |
| Feedback moves pole −1 → −(1+K) | `test_closed_loop_pole_placement` | −5 for K=4 |
| Pendulum open-loop RHP pole | `test_pendulum_open_loop_has_rhp_pole` | ±3.50 |
| PD places poles in LHP | `test_pd_controller_stabilises_poles` | −2.53, −9.97 |
| Insufficient gain stays unstable | `test_pd_controller_unstable_when_gain_too_low` | RHP pole |
| Simulated stabilisation | `test_pendulum_simulation_returns_to_upright` | θ(8s)<1e-3, settle 1.66 s |
