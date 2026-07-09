"""Fourier transforms -- CTFT, DTFT and the DFT (Lectures 8, 9, 11).

Continuous-time Fourier transform
---------------------------------
    X(jw) = integral x(t) e^{-j w t} dt,   x(t) = (1/2pi) integral X(jw) e^{j w t} dw.

We approximate the analysis integral on a finite, densely sampled window.  With
samples x[n] = x(t0 + n*dt), the correct scaling that turns the DFT into an
estimate of the CTFT is

    X(jw_m) ~ dt * sum_n x[n] e^{-j w_m t_n}.

``ctft`` returns the transform on an arbitrary angular-frequency grid so it can
be compared directly against closed-form pairs (rect <-> sinc, one-sided
exponential <-> 1/(a+jw)).

Discrete-time Fourier transform
-------------------------------
    X(e^{jW}) = sum_n x[n] e^{-j W n},  2pi-periodic in W.

``dtft`` evaluates this on a grid of digital frequencies.
"""

from __future__ import annotations

import numpy as np


def ctft(x: np.ndarray, t: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Numeric CTFT of samples ``x`` at times ``t`` on the frequency grid ``w``.

    Uses a uniform-``dt`` Riemann sum of the analysis integral.
    """
    x = np.asarray(x, dtype=complex)
    t = np.asarray(t, dtype=float)
    w = np.asarray(w, dtype=float)
    dt = t[1] - t[0]
    # X(w_m) = dt * sum_n x_n e^{-j w_m t_n}  -> outer product, vectorised.
    phase = np.exp(-1j * np.outer(w, t))
    return dt * phase @ x


def rect_ctft(w: np.ndarray, width: float) -> np.ndarray:
    """Analytic CTFT of the unit-height rectangular pulse of total ``width``.

    rect(t) = 1 for |t| < width/2  <-->  X(jw) = 2 sin(w*width/2)/w = width*sinc.
    """
    w = np.asarray(w, dtype=float)
    T1 = width / 2.0
    out = np.empty_like(w)
    nz = w != 0
    out[~nz] = 2.0 * T1
    out[nz] = 2.0 * np.sin(w[nz] * T1) / w[nz]
    return out.astype(complex)


def exp_ctft(w: np.ndarray, a: float) -> np.ndarray:
    """Analytic CTFT of e^{-a t} u(t): X(jw) = 1/(a + jw), a > 0."""
    w = np.asarray(w, dtype=float)
    return 1.0 / (a + 1j * w)


def dtft(x: np.ndarray, W: np.ndarray, n0: int = 0) -> np.ndarray:
    """DTFT of finite sequence ``x`` (first sample index ``n0``) at frequencies ``W``."""
    x = np.asarray(x, dtype=complex)
    W = np.asarray(W, dtype=float)
    n = n0 + np.arange(len(x))
    phase = np.exp(-1j * np.outer(W, n))
    return phase @ x


def dft(x: np.ndarray) -> np.ndarray:
    """Length-N DFT (thin wrapper over the FFT)."""
    return np.fft.fft(np.asarray(x, dtype=complex))


def parseval_dtft_energy(x: np.ndarray) -> float:
    """Signal energy sum_n |x[n]|^2 (equals (1/2pi) integral |X|^2 dW)."""
    return float(np.sum(np.abs(np.asarray(x)) ** 2))
