"""Laplace & z-domain -- pole/zero, 2nd-order response, Butterworth (HW20-HW24)."""

import numpy as np
import pytest

from ss import laplace as LP
from ss import ztransform as Z


# --------------------------------------------------------------------------- #
# Laplace / second-order systems.                                             #
# --------------------------------------------------------------------------- #
def test_second_order_poles():
    """H(s)=wn^2/(s^2+2 zeta wn s+wn^2) has poles at -zeta wn +- j wn sqrt(1-z^2)."""
    wn, zeta = 3.0, 0.4
    _, den = LP.second_order(wn, zeta)
    _, poles = LP.poles_zeros([1.0], den)
    exp_real = -zeta * wn
    exp_imag = wn * np.sqrt(1 - zeta ** 2)
    assert np.allclose(sorted(poles.real), [exp_real, exp_real], atol=1e-9)
    assert np.allclose(sorted(np.abs(poles.imag)), [exp_imag, exp_imag], atol=1e-9)


@pytest.mark.parametrize("zeta", [0.1, 0.2, 0.3, 0.5, 0.7])
def test_step_overshoot_matches_theory(zeta):
    wn = 2.0
    num, den = LP.second_order(wn, zeta)
    t = np.linspace(0, 15, 8000)
    y = LP.step_response(num, den, t)
    os_meas, tp_meas = LP.measured_overshoot(t, y, yss=1.0)
    assert abs(os_meas - LP.overshoot_theory(zeta)) < 5e-3
    assert abs(tp_meas - LP.peak_time_theory(wn, zeta)) < 5e-3


def test_stability_classification():
    assert LP.is_stable([1, 3, 2])        # roots -1, -2
    assert not LP.is_stable([1, -1, 2])   # complex roots in RHP
    assert not LP.is_stable([1, 0, 4])    # poles on imag axis (not strictly LHP)


# --------------------------------------------------------------------------- #
# z-transform / Butterworth.                                                  #
# --------------------------------------------------------------------------- #
def test_butterworth_magnitude_squared():
    """scipy analog Butterworth matches the maximally-flat closed form."""
    from scipy.signal import freqs
    N, wc = 4, 2 * np.pi
    b, a = Z.butter_analog(N, wc)
    w = np.linspace(0, 8 * wc, 3000)
    _, H = freqs(b, a, worN=w)
    assert np.max(np.abs(np.abs(H) ** 2 - Z.butter_mag_squared(w, wc, N))) < 1e-10


def test_butterworth_minus3db_at_cutoff():
    from scipy.signal import freqs
    N, wc = 3, 5.0
    b, a = Z.butter_analog(N, wc)
    _, H = freqs(b, a, worN=np.array([wc]))
    assert abs(np.abs(H[0]) ** 2 - 0.5) < 1e-6


def test_bilinear_preserves_stability():
    """A stable analog filter maps to a stable digital filter (poles in |z|<1)."""
    b, a = Z.butter_analog(4, 2 * np.pi)
    bz, az = Z.bilinear(b, a, fs=10.0)
    assert Z.is_stable_z(az)
    _, poles = Z.poles_zeros_z(bz, az)
    assert np.all(np.abs(poles) < 1.0)


def test_unstable_z_system_detected():
    """A pole outside the unit circle is flagged unstable."""
    # H(z) with a pole at z = 1.5: den = 1 - 1.5 z^{-1}
    assert not Z.is_stable_z([1.0, -1.5])
    assert Z.is_stable_z([1.0, -0.5])


def test_dt_frequency_response_matches_freqz():
    from scipy.signal import freqz
    b = np.array([0.2, 0.3, 0.2])
    a = np.array([1.0, -0.4, 0.1])
    W = np.linspace(0, np.pi, 300)
    _, H_ref = freqz(b, a, worN=W)
    assert np.allclose(Z.dt_frequency_response(b, a, W), H_ref, atol=1e-12)
