"""z-domain analysis and CT->DT filter mapping (Lectures 22-24; HW22-HW24).

A causal DT LTI system with rational H(z) is stable iff all poles lie strictly
inside the unit circle.  We provide pole/zero extraction, the two classic
continuous-to-discrete mappings from the course --

* **impulse invariance**: match the impulse responses (h_d[n] = Ts * h_c(nTs)),
* **bilinear transform**: s = (2/Ts)(z-1)/(z+1), which maps the entire jw axis
  onto the unit circle (with frequency warping) and preserves stability --

and Butterworth low-pass design (maximally-flat magnitude), verified against
its defining magnitude-squared response |H(jw)|^2 = 1/(1 + (w/wc)^{2N}).
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def poles_zeros_z(num, den):
    """Zeros and poles of H(z) = num/den (coefficients in z^{-1}, lfilter order)."""
    z, p, _ = signal.tf2zpk(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    return z, p


def is_stable_z(den) -> bool:
    """Causal DT stability: all poles strictly inside the unit circle."""
    poles = np.roots(np.asarray(den, dtype=float))
    return bool(np.all(np.abs(poles) < 1.0))


def bilinear(num_s, den_s, fs: float):
    """Bilinear transform of an analog H(s) to a digital H(z) at rate ``fs``."""
    return signal.bilinear(np.asarray(num_s, dtype=float),
                           np.asarray(den_s, dtype=float), fs=fs)


def butter_analog(N: int, wc: float):
    """Analog Butterworth low-pass prototype H(s), order ``N``, cutoff ``wc`` (rad/s)."""
    return signal.butter(N, wc, btype="low", analog=True, output="ba")


def butter_mag_squared(w: np.ndarray, wc: float, N: int) -> np.ndarray:
    """Defining Butterworth magnitude-squared: 1/(1 + (w/wc)^{2N})."""
    w = np.asarray(w, dtype=float)
    return 1.0 / (1.0 + (w / wc) ** (2 * N))


def digital_butter(N: int, wc_norm: float):
    """Digital Butterworth (b, a); ``wc_norm`` in (0, 1) is cutoff / (fs/2)."""
    return signal.butter(N, wc_norm, btype="low", output="ba")


def freq_response_z(num, den, worN: int = 512):
    """Digital frequency response ``(W, H)`` over W in [0, pi]."""
    W, H = signal.freqz(np.asarray(num, dtype=float), np.asarray(den, dtype=float),
                        worN=worN)
    return W, H


def dt_frequency_response(b, a, W: np.ndarray):
    """Evaluate H(e^{jW}) of a DT LCCDE directly at digital frequencies ``W``."""
    b = np.asarray(b, dtype=complex)
    a = np.asarray(a, dtype=complex)
    W = np.asarray(W, dtype=float)
    ejw = np.exp(-1j * np.outer(W, np.arange(len(b))))
    ejwa = np.exp(-1j * np.outer(W, np.arange(len(a))))
    return (ejw @ b) / (ejwa @ a)
