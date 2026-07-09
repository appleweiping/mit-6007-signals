"""Amplitude modulation (Lectures 13-15; HW13-HW15).

Three schemes from the course:

* **DSB-SC** (double-sideband suppressed carrier):  y(t) = x(t) cos(w_c t).
  Coherent demodulation multiplies again by cos(w_c t) and low-pass filters,
  recovering x(t)/2 (the sum-frequency term at 2 w_c is filtered out).

* **Standard AM** (with carrier):  y(t) = (1 + m*x(t)) cos(w_c t) with the
  modulation index m chosen so 1 + m*x >= 0, which allows non-coherent
  *envelope* detection.

* **SSB** (single sideband): formed from the analytic signal so that only the
  upper (or lower) sideband survives, halving the bandwidth.

The low-pass filter is a zero-phase FIR (windowed-sinc) so recovered signals
line up with the message in time.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, filtfilt, hilbert


def dsb_modulate(x: np.ndarray, t: np.ndarray, fc: float) -> np.ndarray:
    """DSB-SC: y(t) = x(t) cos(2*pi*fc*t)."""
    t = np.asarray(t, dtype=float)
    return np.asarray(x, dtype=float) * np.cos(2 * np.pi * fc * t)


def am_modulate(x: np.ndarray, t: np.ndarray, fc: float, m: float = 0.5) -> np.ndarray:
    """Standard AM with carrier: y(t) = (1 + m*x_norm) cos(2*pi*fc*t).

    ``x`` is normalised to unit peak first so ``m`` is the true modulation index.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    xn = x / np.max(np.abs(x))
    return (1.0 + m * xn) * np.cos(2 * np.pi * fc * t)


def _lowpass(sig: np.ndarray, cutoff: float, fs: float, numtaps: int = 255) -> np.ndarray:
    """Zero-phase low-pass filter (windowed-sinc FIR applied with filtfilt)."""
    taps = firwin(numtaps, cutoff, fs=fs)
    return filtfilt(taps, [1.0], np.asarray(sig, dtype=float))


def dsb_demodulate(y: np.ndarray, t: np.ndarray, fc: float, fs: float,
                   cutoff: float) -> np.ndarray:
    """Coherent demodulation of DSB-SC.  Returns the recovered message (~x).

    y*cos = x*cos^2 = x/2 + (x/2)cos(2 w_c t).  Low-pass -> x/2, then *2.
    """
    t = np.asarray(t, dtype=float)
    mixed = np.asarray(y, dtype=float) * np.cos(2 * np.pi * fc * t)
    return 2.0 * _lowpass(mixed, cutoff, fs)


def envelope_detect(y: np.ndarray, fs: float, cutoff: float) -> np.ndarray:
    """Non-coherent envelope detector: |analytic signal|, then smooth."""
    env = np.abs(hilbert(np.asarray(y, dtype=float)))
    return _lowpass(env, cutoff, fs)


def ssb_modulate(x: np.ndarray, t: np.ndarray, fc: float, upper: bool = True) -> np.ndarray:
    """Single-sideband modulation via the analytic (Hilbert) signal.

    Upper sideband: y = x cos(w_c t) - xhat sin(w_c t), where xhat is the
    Hilbert transform of x.  This keeps only frequencies above f_c.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    xhat = np.imag(hilbert(x))
    if upper:
        return x * np.cos(2 * np.pi * fc * t) - xhat * np.sin(2 * np.pi * fc * t)
    return x * np.cos(2 * np.pi * fc * t) + xhat * np.sin(2 * np.pi * fc * t)


def spectrum(sig: np.ndarray, fs: float):
    """One-sided magnitude spectrum ``(freqs_Hz, |X|)`` of a real signal."""
    sig = np.asarray(sig, dtype=float)
    N = len(sig)
    mag = np.abs(np.fft.rfft(sig)) / N
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    return freqs, mag
