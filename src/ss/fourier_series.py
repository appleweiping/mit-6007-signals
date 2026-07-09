"""Fourier series -- continuous- and discrete-time (Lectures 7, 10; HW07, HW10).

Continuous time
---------------
A T-periodic signal x(t) has the synthesis / analysis pair

    x(t) = sum_k a_k e^{j k w0 t},   a_k = (1/T) integral_T x(t) e^{-j k w0 t} dt,

with w0 = 2*pi/T.  ``ctfs_analysis`` estimates a_k by numerical integration
over one period; ``ctfs_synthesis`` sums the truncated series.  Truncating at
|k| <= N gives the least-squares (energy-minimising) band-limited approximation,
so the reconstruction error decreases monotonically with N (except at
discontinuities, where the Gibbs overshoot persists at ~9%).

Discrete time
-------------
An N-periodic sequence has a *finite* Fourier series (exactly N coefficients):

    x[n] = sum_{k=0}^{N-1} a_k e^{j k (2pi/N) n},   a_k = (1/N) sum_n x[n] e^{-j k (2pi/N) n}.

Because the sum is finite, DTFS synthesis reconstructs x[n] exactly (to machine
precision) -- there is no Gibbs phenomenon.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Continuous-time Fourier series.                                             #
# --------------------------------------------------------------------------- #
def ctfs_analysis(x: np.ndarray, T: float, N: int, dt: float) -> np.ndarray:
    """Estimate a_{-N..N} by integrating one period of ``x`` (samples, step dt).

    ``x`` must contain exactly the samples of one period on ``[0, T)``.
    Returns a complex array of length ``2N+1`` indexed k = -N .. N.
    """
    x = np.asarray(x, dtype=float)
    t = dt * np.arange(len(x))
    w0 = 2.0 * np.pi / T
    ks = np.arange(-N, N + 1)
    a = np.empty(len(ks), dtype=complex)
    for i, k in enumerate(ks):
        a[i] = (1.0 / T) * np.sum(x * np.exp(-1j * k * w0 * t)) * dt
    return a


def ctfs_synthesis(a: np.ndarray, T: float, t: np.ndarray) -> np.ndarray:
    """Reconstruct x(t) from coefficients ``a`` (indexed k = -N .. N)."""
    a = np.asarray(a, dtype=complex)
    N = (len(a) - 1) // 2
    w0 = 2.0 * np.pi / T
    t = np.asarray(t, dtype=float)
    ks = np.arange(-N, N + 1)
    xr = np.zeros_like(t, dtype=complex)
    for k, ak in zip(ks, a):
        xr += ak * np.exp(1j * k * w0 * t)
    return xr.real


def square_wave_coeffs(T: float, T1: float, N: int) -> np.ndarray:
    """Analytic CTFS coefficients of the even {0,1} square wave.

    x(t) = 1 for |t| < T1, 0 for T1 < |t| < T/2.  Then a_0 = 2*T1/T and
    a_k = sin(k*w0*T1)/(k*pi) for k != 0 (Oppenheim & Willsky Example 3.5).
    Returns a_{-N..N}.
    """
    w0 = 2.0 * np.pi / T
    ks = np.arange(-N, N + 1)
    a = np.empty(len(ks), dtype=complex)
    for i, k in enumerate(ks):
        if k == 0:
            a[i] = 2.0 * T1 / T
        else:
            a[i] = np.sin(k * w0 * T1) / (k * np.pi)
    return a


def parseval_ct(a: np.ndarray) -> float:
    """Average power from the coefficients: sum |a_k|^2 (Parseval, CT)."""
    return float(np.sum(np.abs(np.asarray(a)) ** 2))


# --------------------------------------------------------------------------- #
# Discrete-time Fourier series.                                               #
# --------------------------------------------------------------------------- #
def dtfs_analysis(x: np.ndarray) -> np.ndarray:
    """DTFS coefficients a_k, k = 0 .. N-1, of one period ``x`` (length N).

    a_k = (1/N) sum_{n=0}^{N-1} x[n] e^{-j k (2pi/N) n} = (1/N) * DFT(x).
    """
    x = np.asarray(x, dtype=complex)
    return np.fft.fft(x) / len(x)


def dtfs_synthesis(a: np.ndarray) -> np.ndarray:
    """Reconstruct one period of x[n] from DTFS coefficients ``a`` (length N)."""
    a = np.asarray(a, dtype=complex)
    return np.fft.ifft(a * len(a))


def parseval_dt(a: np.ndarray) -> float:
    """Average power of an N-periodic signal: sum_{k} |a_k|^2 (Parseval, DT)."""
    return float(np.sum(np.abs(np.asarray(a)) ** 2))
