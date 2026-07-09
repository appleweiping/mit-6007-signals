"""Elementary continuous- and discrete-time signals.

These are the building blocks used throughout RES.6-007: the unit step, the
unit impulse (a numeric approximation for CT, the Kronecker delta for DT), the
rectangular pulse, and periodic waveforms (square / sawtooth / triangle) whose
Fourier coefficients have closed forms we can check against.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Continuous-time elementary signals (sampled on a dense grid).                #
# --------------------------------------------------------------------------- #
def time_axis(t0: float, t1: float, dt: float) -> np.ndarray:
    """Uniform CT sampling grid on ``[t0, t1)`` with step ``dt``."""
    n = int(round((t1 - t0) / dt))
    return t0 + dt * np.arange(n)


def unit_step(t: np.ndarray) -> np.ndarray:
    """Continuous-time unit step u(t); u(0) = 1 by the course convention."""
    return (np.asarray(t) >= 0).astype(float)


def rect(t: np.ndarray, width: float, t0: float = 0.0) -> np.ndarray:
    """Rectangular pulse of unit height, total ``width``, centred at ``t0``.

    Equals 1 on ``|t - t0| < width/2``.  This is the signal whose CTFT is a
    ``sinc`` (Lecture 8 / HW08).
    """
    t = np.asarray(t, dtype=float)
    return (np.abs(t - t0) < width / 2.0).astype(float)


def exp_decay(t: np.ndarray, a: float) -> np.ndarray:
    """Causal decaying exponential e^{-a t} u(t), a > 0."""
    t = np.asarray(t, dtype=float)
    return np.where(t >= 0, np.exp(-a * t), 0.0)


# --------------------------------------------------------------------------- #
# Periodic continuous-time waveforms with known Fourier-series coefficients.   #
# --------------------------------------------------------------------------- #
def square_wave(t: np.ndarray, T: float, duty: float = 0.5) -> np.ndarray:
    """Even square wave, period ``T``, taking values +1 / 0.

    Value is 1 where ``(t mod T)`` lies within the central fraction ``duty`` of
    the period (symmetric about t = 0), else 0.  With ``duty = 2*T1/T`` this is
    the canonical Oppenheim & Willsky example whose coefficients are
    ``a_k = sin(k*w0*T1)/(k*pi)`` and ``a_0 = 2*T1/T``.
    """
    t = np.asarray(t, dtype=float)
    phase = np.mod(t + duty * T / 2.0, T)  # shift so the pulse is centred
    return (phase < duty * T).astype(float)


def sawtooth_wave(t: np.ndarray, T: float) -> np.ndarray:
    """Sawtooth ramp from -1 to +1 over each period (odd, zero mean)."""
    t = np.asarray(t, dtype=float)
    return 2.0 * (np.mod(t, T) / T) - 1.0


def triangle_wave(t: np.ndarray, T: float) -> np.ndarray:
    """Symmetric triangle wave in [-1, 1], period ``T`` (even, zero mean)."""
    t = np.asarray(t, dtype=float)
    frac = np.mod(t, T) / T
    return 2.0 * np.abs(2.0 * (frac - 0.5)) - 1.0


# --------------------------------------------------------------------------- #
# Discrete-time elementary signals.                                            #
# --------------------------------------------------------------------------- #
def dt_impulse(n: np.ndarray, n0: int = 0) -> np.ndarray:
    """Discrete-time unit impulse delta[n - n0]."""
    return (np.asarray(n) == n0).astype(float)


def dt_step(n: np.ndarray, n0: int = 0) -> np.ndarray:
    """Discrete-time unit step u[n - n0]."""
    return (np.asarray(n) >= n0).astype(float)


def dt_exp(n: np.ndarray, a: float) -> np.ndarray:
    """Causal geometric sequence a^n u[n]."""
    n = np.asarray(n)
    return np.where(n >= 0, np.power(float(a), n.astype(float)), 0.0)
