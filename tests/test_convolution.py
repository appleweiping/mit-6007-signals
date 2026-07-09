"""Convolution & LTI systems -- machine-checkable correctness (HW04-HW06)."""

import numpy as np
import pytest
from scipy.signal import lfilter

from ss import convolution as C
from ss import signals as S


def test_dt_convolution_matches_numpy():
    """Our from-scratch DT convolution equals numpy's on random sequences."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        x = rng.standard_normal(rng.integers(1, 30))
        h = rng.standard_normal(rng.integers(1, 30))
        assert np.allclose(C.dt_convolve(x, h), np.convolve(x, h), atol=1e-12)


def test_convolution_commutes():
    x = np.array([1.0, 2.0, -1.0, 3.0])
    h = np.array([0.5, -0.5, 2.0])
    assert np.allclose(C.dt_convolve(x, h), C.dt_convolve(h, x))


def test_impulse_is_identity():
    """Convolving with the unit impulse returns the signal unchanged."""
    x = np.array([2.0, -3.0, 5.0, 1.0])
    delta = np.array([1.0])
    assert np.allclose(C.dt_convolve(x, delta), x)


def test_geometric_convolution_closed_form():
    """(a^n u[n]) * (b^n u[n]) = (a^{n+1}-b^{n+1})/(a-b) for a != b."""
    a, b, N = 0.8, 0.5, 15
    n = np.arange(N)
    xa = a ** n
    xb = b ** n
    y = C.dt_convolve(xa, xb)[:N]
    closed = (a ** (n + 1) - b ** (n + 1)) / (a - b)
    assert np.allclose(y, closed, atol=1e-10)


def test_ct_rect_convolution_is_triangle():
    """Two identical unit rects convolve to a unit-height triangle."""
    dt = 5e-4
    t = S.time_axis(-1.0, 3.0, dt)
    p = S.rect(t, width=1.0, t0=0.5)
    y = C.ct_convolve(p, p, dt)
    t_y = 2 * t[0] + dt * np.arange(len(y))
    tri = np.clip(1.0 - np.abs(t_y - 1.0), 0.0, None)
    assert np.max(np.abs(y - tri)) < 5e-3
    assert abs(np.max(y) - 1.0) < 5e-3


def test_diffeq_impulse_response_matches_lfilter():
    """Recursive impulse response equals scipy.lfilter's for an IIR system."""
    b = [1.0, 0.4]
    a = [1.0, -0.7, 0.1]
    n = 60
    h = C.impulse_response_from_diffeq(b, a, n)
    imp = np.zeros(n)
    imp[0] = 1.0
    assert np.allclose(h, lfilter(b, a, imp), atol=1e-12)


def test_step_response_is_running_sum():
    h = np.array([1.0, 0.5, 0.25, 0.125])
    assert np.allclose(C.step_response(h), np.cumsum(h))


@pytest.mark.parametrize("a", [0.5, 0.9, 1.5])
def test_exp_system_step_response(a):
    """CT exponential system step response -> (1-e^{-at})/a."""
    dt = 5e-4
    t = S.time_axis(-0.5, 4.0, dt)
    h = S.exp_decay(t, a)
    step = S.unit_step(t)
    s = np.convolve(step, h) * dt
    t_s = 2 * t[0] + dt * np.arange(len(s))
    m = (t_s >= 0.2) & (t_s <= 3.0)
    ana = (1.0 - np.exp(-a * t_s)) / a
    assert np.max(np.abs(s[m] - ana[m])) < 5e-3
