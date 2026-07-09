# Problem Sets 16–19 — Sampling, Reconstruction & Aliasing

Covers HW16 (Sampling), HW17 (Interpolation), HW18 (Discrete-Time Processing of
Continuous-Time Signals), HW19 (Discrete-Time Sampling).

Numerical backing: `src/ss/sampling.py`, `tests/test_sampling.py`, `demos/07`.

---

## 1. The sampling theorem (HW16)

**Statement.** If `x(t)` is band-limited (`X(jω) = 0` for `|ω| > ω_M`), it is
uniquely determined by its samples `x(nT)` provided the sampling frequency
`ω_s = 2π/T` satisfies

```
ω_s > 2 ω_M     (Nyquist rate = 2 ω_M).
```

**Why.** Ideal (impulse-train) sampling replicates the spectrum at every
multiple of `ω_s`:
```
X_s(jω) = (1/T) Σ_k X(j(ω − k ω_s)).
```
If `ω_s > 2ω_M` the replicas don't overlap and an ideal low-pass of gain `T` and
cutoff `ω_s/2` extracts the original baseband copy. If `ω_s ≤ 2ω_M` the replicas
overlap and the high frequencies **alias** into the baseband — irreversibly.

## 2. Ideal reconstruction / interpolation (HW17)

The ideal low-pass reconstruction is band-limited (sinc) interpolation:
```
x_r(t) = Σ_n x[n] · sinc((t − nT)/T),   sinc(u) = sin(πu)/(πu).
```
Each sample contributes a sinc that is 1 at its own instant and 0 at all other
sample instants. `sinc_interp` implements exactly this. For an 8 Hz tone sampled
at 50 Hz (well above the 16 Hz Nyquist rate) the reconstruction RMS error is
**0.0036** (`test_sinc_reconstruction_above_nyquist`).

**Zero-order hold vs ideal.** A practical DAC holds each sample (ZOH), whose
frequency response is `T·sinc(ωT/2)e^{−jωT/2}` — this droops across the band and
passes spectral images, so a reconstruction (anti-imaging) filter is needed.
This is the compensation problem of HW17.

## 3. The aliasing / folding rule (HW19)

A real sinusoid at `f₀`, sampled at `f_s`, is indistinguishable from a baseband
tone at the **folded** frequency

```
f_alias = |((f₀ + f_s/2) mod f_s) − f_s/2|,
```

equivalently: reduce `f₀` modulo `f_s`, then reflect anything above `f_s/2` back
down. `alias_frequency` implements this and it predicts the FFT-peak of the
sampled signal **exactly** (max error `0.0 Hz`) across a sweep:

| true f₀ (Hz) | 10 | 30 | 45 | 55 | 70 | 90 | 110 | 130 | 190 |
|---|---|---|---|---|---|---|---|---|---|
| predicted alias (Hz) | 10 | 30 | 45 | **45** | **30** | **10** | **10** | **30** | **10** |
| observed FFT peak (Hz) | 10 | 30 | 45 | 45 | 30 | 10 | 10 | 30 | 10 |

(`f_s = 100 Hz`; bold = frequencies above Nyquist that fold down. See
`test_alias_prediction_matches_fft_peak`.)

**Concrete under-sampling.** A 42 Hz tone sampled at 50 Hz has
`f_alias = 50 − 42 = 8 Hz`. Sinc reconstruction from those samples produces a
pure 8 Hz tone: its RMS distance from the true 42 Hz signal is **1.0** (totally
wrong), while the FFT peak of the reconstruction is **8.1 Hz**, matching the
predicted alias (`test_undersampling_reconstructs_to_alias`). This is the
"wagon-wheel" effect and the reason an anti-alias filter must precede any ADC.

## 4. DT processing of CT signals (HW18)

Sampling → DT filter `H_d(e^{jΩ})` → reconstruction implements an *effective*
continuous-time filter
```
H_eff(jω) = H_d(e^{jωT})     for  |ω| < π/T,
```
provided the input is band-limited so no aliasing occurs. This is the theoretical
basis of all digital signal processing of analog signals, and it connects
directly to the CT→DT filter mappings of HW23 (see psets 20–24 write-up).

---

### Verification summary

| Result | Where | Measured |
|---|---|---|
| Alias folding formula (9-point sweep) | `test_alias_frequency_formula` | exact |
| Alias predicts FFT peak | `test_alias_prediction_matches_fft_peak` | err 0.0 Hz |
| Sinc reconstruction above Nyquist | `test_sinc_reconstruction_above_nyquist` | RMSE 0.0036 |
| Under-sampled → alias tone | `test_undersampling_reconstructs_to_alias` | peak 8.1 Hz = alias |
