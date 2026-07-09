# Problem Sets 7–11 — Fourier Series & Transforms

Covers HW07 (Continuous-Time Fourier Series), HW08 (Continuous-Time Fourier
Transform), HW09 (Fourier Transform Properties), HW10 (Discrete-Time Fourier
Series), HW11 (Discrete-Time Fourier Transform).

Numerical backing: `src/ss/fourier_series.py`, `src/ss/fourier_transform.py`,
`tests/test_fourier.py`, `demos/02–04`.

---

## 1. CT Fourier series of a square wave (HW07)

**Problem.** The even periodic square wave `x(t)` has period `T`, equals 1 for
`|t| < T₁` and 0 for `T₁ < |t| < T/2`. Find its Fourier-series coefficients.

**Solution.** With `ω₀ = 2π/T`,
```
a₀ = (1/T)∫_{−T₁}^{T₁} 1 dt = 2T₁/T,
a_k = (1/T)∫_{−T₁}^{T₁} e^{−jkω₀t} dt = sin(kω₀T₁)/(kπ),   k ≠ 0.
```
This is the classic `sinc` envelope of the line spectrum. Our numerical analysis
integral matches this closed form to `5e-5` (`test_ctfs_coeffs_match_analytic_square_wave`).
With `duty = 2T₁/T = 1/2` we measure `a₀ = 0.5` exactly.

**Convergence & Gibbs (HW07).** The truncated sum
`x_N(t) = Σ_{|k|≤N} a_k e^{jkω₀t}` is the least-squares band-limited fit, so the
RMS error away from the discontinuities falls monotonically:

| N | 1 | 3 | 7 | 15 | 31 | 63 |
|---|---|---|---|---|---|---|
| RMS | 0.175 | 0.098 | 0.047 | 0.031 | 0.015 | 0.0074 |

At a jump the partial sum always overshoots by **≈ 8.9 %** of the jump height,
no matter how large `N` is — the Gibbs phenomenon. Measured overshoot: `0.0895`
(`test_gibbs_overshoot_about_nine_percent`).

**Parseval (HW07).** `(1/T)∫_T |x|² dt = Σ_k |a_k|²`. For the square wave the
time-average power is `2T₁/T = 0.5`; the coefficient sum converges to the same
value (rel. error `1e-4` at 3000 harmonics).

## 2. CT Fourier transform pairs (HW08)

**Problem.** Find the CTFT of (a) the rectangular pulse and (b) `e^{−at}u(t)`.

**Solution.**
```
(a)  x(t)=1, |t|<T₁   ⟷   X(jω) = 2 sin(ωT₁)/ω = 2T₁ · sinc(ωT₁/π).
(b)  x(t)=e^{−at}u(t) ⟷   X(jω) = 1/(a + jω),  a > 0.
```
Both are verified against a direct numerical evaluation of the analysis integral:
rect↔sinc to `4e-3`, exp↔`1/(a+jω)` to `2e-3` (grid-limited);
see `test_ctft_rect_is_sinc` and `demos/03`.

## 3. Fourier-transform properties (HW09)

**Time shift.** `x(t − t₀) ⟷ e^{−jωt₀} X(jω)`: the magnitude spectrum is
unchanged and only a linear phase `−ωt₀` is added. Verified to `3e-15`
(`test_ctft_time_shift_property`).

**Convolution theorem.** `x ∗ h ⟷ X(jω) H(jω)`. We convolve a rectangle with a
decaying exponential in time and confirm the transform of the result equals the
product of transforms to `6e-13` (`test_convolution_theorem`). This is the
frequency-domain reason an LTI system acts as a **filter**: it multiplies the
input spectrum by `H(jω)`.

**Duality / scaling.** `x(at) ⟷ (1/|a|) X(jω/a)` — compression in time is
expansion in frequency (the time–bandwidth trade-off underlying sampling).

## 4. DT Fourier series (HW10)

An `N`-periodic sequence has a **finite** Fourier series with exactly `N`
coefficients:
```
x[n] = Σ_{k=0}^{N−1} a_k e^{jk(2π/N)n},   a_k = (1/N) Σ_n x[n] e^{−jk(2π/N)n}.
```
Because the sum is finite there is **no Gibbs phenomenon**: synthesis
reconstructs `x[n]` exactly. Measured reconstruction error: `4e-16`
(`test_dtfs_reconstruction_exact`). Parseval holds exactly too (`1e-16`).

## 5. DT Fourier transform (HW11)

**Problem.** Find the DTFT of the length-`L` rectangular pulse `x[n]=1`,
`0 ≤ n ≤ L−1`.

**Solution.** Summing a finite geometric series,
```
X(e^{jΩ}) = Σ_{n=0}^{L−1} e^{−jΩn} = e^{−jΩ(L−1)/2} · sin(ΩL/2)/sin(Ω/2).
```
The magnitude is the **Dirichlet kernel**. Verified to `2e-15` for
`L ∈ {4,7,11}` (`test_dtft_rect_is_dirichlet`). We also confirm the `N`-point
DFT equals the DTFT sampled at `Ω = 2πk/N` (`test_dft_matches_dtft_samples`).

---

### Verification summary

| Result | Where | Measured |
|---|---|---|
| CTFS coeffs = `sin(kω₀T₁)/(kπ)` | `test_ctfs_coeffs...` | 5e-5 |
| Reconstruction RMS ↓ with N | `test_ctfs_reconstruction...` | monotone, 7e-3 @ N=63 |
| Gibbs overshoot | `test_gibbs...` | 8.9 % |
| rect ↔ sinc | `test_ctft_rect_is_sinc` | 4e-3 |
| time-shift property | `test_ctft_time_shift...` | 3e-15 |
| convolution theorem | `test_convolution_theorem` | 6e-13 |
| DTFS exact reconstruction | `test_dtfs_reconstruction...` | 4e-16 |
| rect DTFT = Dirichlet | `test_dtft_rect_is_dirichlet` | 2e-15 |
