"""Laplace-domain analysis and second-order CT systems (Lectures 20-21).

A rational transfer function H(s) = N(s)/D(s) is characterised by its poles
(roots of D) and zeros (roots of N).  The poles determine stability (all in the
open left-half plane <=> a causal system is stable) and the transient shape.

For the canonical second-order system

    H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2),

the underdamped (0 < zeta < 1) step response has closed-form peak overshoot and
peak time that we check numerically against a simulated step response:

    overshoot = exp(-pi*zeta / sqrt(1 - zeta^2)),
    t_peak    = pi / (wn * sqrt(1 - zeta^2)).
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def poles_zeros(num, den):
    """Return ``(zeros, poles)`` of H(s) = num/den (coefficients, high power first)."""
    zeros = np.roots(np.asarray(num, dtype=float)) if len(np.atleast_1d(num)) > 1 else np.array([])
    poles = np.roots(np.asarray(den, dtype=float))
    return zeros, poles


def is_stable(den) -> bool:
    """Causal CT stability: every pole strictly in the left-half plane."""
    poles = np.roots(np.asarray(den, dtype=float))
    return bool(np.all(np.real(poles) < 0))


def second_order(wn: float, zeta: float):
    """Coefficients (num, den) of wn^2/(s^2 + 2 zeta wn s + wn^2)."""
    num = [wn ** 2]
    den = [1.0, 2.0 * zeta * wn, wn ** 2]
    return num, den


def step_response(num, den, t: np.ndarray):
    """Simulated step response s(t) of H(s) on the time grid ``t``."""
    sys = signal.lti(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    _, y = signal.step(sys, T=np.asarray(t, dtype=float))
    return y


def overshoot_theory(zeta: float) -> float:
    """Fractional peak overshoot of an underdamped 2nd-order step response."""
    if not 0 < zeta < 1:
        return 0.0
    return float(np.exp(-np.pi * zeta / np.sqrt(1.0 - zeta ** 2)))


def peak_time_theory(wn: float, zeta: float) -> float:
    """Time of the first peak of an underdamped 2nd-order step response."""
    return float(np.pi / (wn * np.sqrt(1.0 - zeta ** 2)))


def measured_overshoot(t: np.ndarray, y: np.ndarray, yss: float | None = None):
    """Measure ``(overshoot, t_peak)`` from a simulated step response.

    Overshoot is relative to the steady-state value ``yss``.  If not given, the
    final sample is used -- but for lightly damped systems that may not have
    settled, so pass the analytic DC gain (H(0)) for an accurate figure.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if yss is None:
        yss = y[-1]
    idx = int(np.argmax(y))
    overshoot = (y[idx] - yss) / yss
    return float(overshoot), float(t[idx])


def frequency_response(num, den, w: np.ndarray):
    """H(jw) evaluated on the angular-frequency grid ``w``."""
    _, H = signal.freqs(np.asarray(num, dtype=float), np.asarray(den, dtype=float),
                        worN=np.asarray(w, dtype=float))
    return H
