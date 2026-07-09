# Problem Sets 12–15 — Filtering & Modulation

Covers HW12 (Filtering), HW13 (Continuous-Time Modulation), HW14 (Demonstration
of Amplitude Modulation), HW15 (Discrete-Time Modulation).

Numerical backing: `src/ss/modulation.py`, `src/ss/ztransform.py`,
`tests/test_modulation.py`, `demos/05–06`.

---

## 1. Frequency response and filtering (HW12)

The response of an LTI system to `e^{jΩn}` is `H(e^{jΩ}) e^{jΩn}`, so
`H(e^{jΩ})` (the DTFT of the impulse response) **is** the filter.

**Problem.** Find the frequency response of the `L`-point moving-average filter
`h[n] = 1/L` for `0 ≤ n ≤ L−1`.

**Solution.** From the Dirichlet kernel (HW11),
```
H(e^{jΩ}) = (1/L) e^{−jΩ(L−1)/2} sin(ΩL/2)/sin(Ω/2).
```
It is a **low-pass** filter with unit DC gain (`H(e^{j0}) = 1`) and nulls at
`Ω = 2πm/L`. Our direct evaluation matches `scipy.signal.freqz` to `5e-16` and
gives DC gain exactly 1 (`demos/05`).

**Application.** A 5 Hz tone is buried under a 60 Hz interferer and broadband
noise (`fs = 1 kHz`). A 201-tap windowed-sinc low-pass (cutoff 15 Hz) attenuates
the 60 Hz component by **56.5 dB** while preserving the 5 Hz tone — a concrete
demonstration that filtering is multiplication of spectra.

**Ideal vs realizable.** The ideal low-pass has impulse response
`h[n] = sin(Ω_c n)/(πn)`, which is non-causal and infinitely long. Windowing it
(truncation × a taper) yields a causal FIR at the cost of a transition band and
passband ripple — the fundamental design trade-off.

## 2. DSB-SC amplitude modulation (HW13)

**Problem.** `y(t) = x(t) cos(ω_c t)` with `x` band-limited to `ω_M < ω_c`.
Show how to recover `x(t)`.

**Solution.** In frequency, multiplication by `cos(ω_c t)` shifts the spectrum:
```
Y(jω) = ½ X(j(ω − ω_c)) + ½ X(j(ω + ω_c)),
```
placing copies of `X` at `±ω_c` (double sideband, **suppressed carrier** — no
impulse at `ω_c`). **Coherent (synchronous) demodulation** multiplies by
`cos(ω_c t)` again:
```
y(t)cos(ω_c t) = x(t)cos²(ω_c t) = ½x(t) + ½x(t)cos(2ω_c t).
```
A low-pass filter removes the `2ω_c` term, leaving `½x(t)`; scaling by 2 recovers
`x(t)`. Measured recovery NRMSE **0.0027** with best-fit gain **1.006**
(`test_dsb_coherent_recovery`).

## 3. Standard AM and envelope detection (HW14)

**Problem.** `y(t) = A(1 + m·x_n(t)) cos(ω_c t)` where `x_n` is the message
normalised to unit peak and `m ≤ 1`. Why does this permit a simple detector?

**Solution.** When `1 + m·x_n(t) ≥ 0` for all `t` (guaranteed by `m ≤ 1`), the
envelope `A(1 + m x_n(t))` never crosses zero, so a **non-coherent envelope
detector** — magnitude of the analytic signal followed by a low-pass — recovers
the message without needing a phase-locked carrier. This is why broadcast AM
transmits the carrier: cheap receivers. The cost is transmitter power spent on
the carrier. Measured envelope-recovery correlation with the message: **0.999**
(`test_am_envelope_recovery`).

**Over-modulation.** If `m > 1` the envelope goes negative, the envelope
detector produces rectified distortion, and coherent detection is required.

## 4. Single sideband & discrete-time modulation (HW15)

**SSB.** DSB carries two identical sidebands — redundant for a real message.
Transmitting one (via the analytic signal `x + j·Hilbert{x}`) halves the
bandwidth:
```
y_USB(t) = x(t)cos(ω_c t) − x̂(t) sin(ω_c t),
```
where `x̂` is the Hilbert transform. We measure the SSB occupied bandwidth at
< 75 % of the DSB bandwidth (`test_ssb_uses_less_bandwidth_than_dsb`; in
`demos/06`, 80 Hz vs 280 Hz at the −20 dB level).

**DT modulation (HW15).** The same relations hold with the DTFT; modulation by
`cos(Ω_c n)` shifts the periodic spectrum by `±Ω_c`. Care is needed because the
DT spectrum is `2π`-periodic, so `Ω_c + Ω_M < π` is required to avoid the shifted
copies overlapping (a form of aliasing).

---

### Verification summary

| Result | Where | Measured |
|---|---|---|
| Moving-avg `H` = freqz | `demos/05` | 5e-16, DC gain 1.0 |
| 60 Hz interferer rejection | `demos/05` | 56.5 dB |
| DSB coherent recovery | `test_dsb_coherent_recovery` | NRMSE 0.0027 |
| AM envelope recovery | `test_am_envelope_recovery` | corr 0.999 |
| SSB bandwidth < DSB | `test_ssb_uses_less_bandwidth...` | 80 vs 280 Hz |
