# MIT 6.007 — Signals and Systems

> A from-scratch computational companion to the RES.6-007 problem sets — an
> independent implementation of **RES.6-007 (6.007) — Signals and Systems**
> (MIT, Alan V. Oppenheim), part of a [csdiy.wiki](https://csdiy.wiki/)
> full-catalog build.

![status](https://img.shields.io/badge/status-complete-brightgreen)
![language](https://img.shields.io/badge/python-3.11-informational)
![tests](https://img.shields.io/badge/pytest-64%20passed-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)

## Overview

RES.6-007 is the classic MIT signals-and-systems course: LTI systems and
convolution, continuous- and discrete-time Fourier analysis, the Laplace and
z-transforms, sampling, filtering, modulation, and feedback. This repo turns
that syllabus into a small, tested Python library (`ss`) plus ten runnable
demos and six solution write-ups. **Every quantitative claim is verified**: the
code reconstructs signals from their Fourier coefficients, predicts exactly where
tones alias, matches step-response overshoot to its closed form, stabilises an
inverted pendulum, and checks each result against an analytic value in a
64-case pytest suite. Nothing is a stub and no number is hand-typed — the tables
below are produced by the code in `results/`.

## Results (measured on Windows, CPU-only, Python 3.11)

`pytest tests/ -q` → **64 passed in ~25 s**. Ten demos regenerate the figures
and JSON metrics under `results/`.

| Topic (problem sets) | What it verifies | Result (measured) |
|---|---|---|
| Convolution & LTI (HW04–06) | from-scratch conv = direct sum; rect∗rect=triangle; diff-eq h[n]=lfilter | conv err **2.7e-15**; triangle err **1e-3**; diff-eq err **0.0** |
| CT Fourier series (HW07) | coeffs = `sin(kω₀T₁)/(kπ)`; Gibbs overshoot; Parseval | coeff err **5e-5**; overshoot **8.95 %**; Parseval rel err **1e-4** |
| CT Fourier transform (HW08–09) | rect↔sinc; time-shift; convolution theorem | rect **4e-3**; time-shift **3e-15**; conv-thm **5.5e-13** |
| DT Fourier (HW10–11) | DTFS *exact* synthesis; rect DTFT = Dirichlet kernel | recon **4e-16**; DTFT err **2e-15** |
| Filtering (HW12) | moving-avg `H`=freqz; pull 5 Hz tone from 60 Hz + noise | freqz err **5e-16**; 60 Hz cut **56.5 dB** |
| Modulation (HW13–15) | DSB coherent demod; AM envelope; SSB half-bandwidth | DSB NRMSE **0.0027**; AM corr **0.999**; SSB 80 vs DSB 280 Hz |
| Sampling & aliasing (HW16–19) | folding formula predicts FFT peak; sinc reconstruction | alias err **0.0 Hz**; sinc RMSE **0.0036** |
| Laplace & 2nd-order (HW20–21) | poles `−ζω_n±jω_d`; overshoot & peak-time vs theory | overshoot err **9e-7**; peak-time err **9e-4** |
| z-transform & Butterworth (HW22–24) | maximally-flat `|H|²`; bilinear preserves stability | Butterworth err **1e-15**; digital max\|pole\| **0.80**, −3 dB match **3e-4 Hz** |
| Feedback & inverted pendulum (HW25–26) | open-loop RHP pole → PD moves poles to LHP; stabilise from 14° tilt | OL poles **±3.50**; CL **−2.53, −9.97**; θ(8 s) **< 1e-3 rad**, settle **1.66 s** |

**Featured figure — sampling & aliasing (`results/figures/07_sampling_aliasing.png`).**
The folding rule predicts the observed FFT peak with **zero** error across a
sweep spanning three Nyquist zones; a 42 Hz tone sampled at 50 Hz reconstructs
as its 8 Hz alias.

![sampling and aliasing](results/figures/07_sampling_aliasing.png)

## Implemented assignments

Grounded from the [OCW assignments page](https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/pages/assignments/)
(26 problem sets HW01–HW26). Covered here across the course's core topics:

- [x] **HW01–03** — Signals & systems: transformations, energy/power, system properties
- [x] **HW04** — Convolution (CT & DT), closed forms
- [x] **HW05** — Properties of LTI systems (impulse/step response, cascade/parallel)
- [x] **HW06** — Systems from differential/difference equations
- [x] **HW07** — Continuous-time Fourier series (synthesis/analysis, Gibbs, Parseval)
- [x] **HW08–09** — Continuous-time Fourier transform & properties
- [x] **HW10–11** — Discrete-time Fourier series & transform
- [x] **HW12** — Filtering & frequency response
- [x] **HW13–15** — Continuous- & discrete-time modulation (DSB / AM / SSB)
- [x] **HW16–19** — Sampling, interpolation, DT processing, aliasing
- [x] **HW20–21** — Laplace transform & second-order systems
- [x] **HW22–24** — z-transform, CT→DT filter mapping, Butterworth
- [x] **HW25–26** — Feedback & the inverted pendulum

Full worked solutions are in [`writeups/`](writeups/).

## Project structure

```
mit-6007-signals/
├── src/ss/            # the library: one module per topic
│   ├── signals.py convolution.py fourier_series.py fourier_transform.py
│   ├── sampling.py modulation.py laplace.py ztransform.py feedback.py
├── demos/             # 10 runnable scripts -> figures + JSON metrics
├── writeups/          # 6 solution write-ups (HW01-06, 07-11, 12-15, 16-19, 20-24, 25-26)
├── tests/             # pytest suite (64 cases) asserting analytic values
└── results/           # figures/, *.json metrics, run_log.txt (evidence)
```

## How to run

```bash
# Python repos use the shared csdiy env (Python 3.11):
#   D:\Project\_csdiy\.venv-ml\Scripts\python.exe
python -m pip install -r requirements.txt   # or reuse the shared venv

# 1) run the full test suite (asserts every analytic value)
python -m pytest tests/ -q

# 2) regenerate figures + metrics under results/ (run demos from the demos dir)
cd demos
python 07_sampling_aliasing.py                # one demo
for f in [0-9]*.py; do python "$f"; done      # all ten (bash); each writes results/
```

## Verification

- **Tests:** `python -m pytest tests/ -q` → `64 passed in ~25s`
  (`results/run_log.txt` captures the full run).
- **Demos:** each `demos/NN_*.py` prints its measured metrics, writes a
  `results/NN_*.json`, and saves `results/figures/NN_*.png`.
- The three checks the course cares about most all hold: Fourier reconstruction
  error is small (DTFS **4e-16**, CTFS RMS ↓ to **7e-3**), sampling/aliasing
  predictions match the FFT peak (**0.0 Hz** error), and from-scratch convolution
  matches the direct sum (**2.7e-15**).

## Tech stack

Python 3.11 · NumPy · SciPy (`signal`, `integrate`) · Matplotlib · pytest.

## Key ideas / what I learned

- An LTI system *is* its impulse response; everything downstream (filtering,
  modulation, sampling) is convolution and its frequency-domain dual.
- Truncated Fourier series minimise energy error but always overshoot jumps by
  ~9 % (Gibbs); the DT Fourier series, being finite, has no such artefact.
- Aliasing is exactly predictable by a folding rule — the reconstruction of an
  under-sampled tone *is* its alias, not noise.
- Poles tell the whole stability story: LHP for CT, inside the unit circle for
  DT, and the bilinear transform preserves this while warping frequency.
- Feedback relocates poles; a right-half-plane (unstable) plant like the inverted
  pendulum becomes stable once a PD loop drags both poles into the LHP.

## Credits & license

Based on the problem sets of **RES.6-007 (6.007) Signals and Systems** by
Prof. Alan V. Oppenheim, MIT OpenCourseWare (Spring 2011). This repository is an
independent educational reimplementation; all course materials, problem
statements, and specifications belong to their original authors — please consult
the [official OCW course](https://ocw.mit.edu/courses/res-6-007-signals-and-systems-spring-2011/)
for the assignments and solutions. Original code in this repo is released under
the [MIT License](LICENSE).
