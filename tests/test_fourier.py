"""Fourier series & transforms -- correctness against closed forms (HW07-HW11)."""

import numpy as np
import pytest

from ss import fourier_series as FS
from ss import fourier_transform as FT
from ss import signals as S


# --------------------------------------------------------------------------- #
# Continuous-time Fourier series.                                             #
# --------------------------------------------------------------------------- #
def test_ctfs_coeffs_match_analytic_square_wave():
    """Numerically integrated a_k match sin(k w0 T1)/(k pi)."""
    T, T1, dt, N = 2.0, 0.5, 1e-4, 30
    t = S.time_axis(0.0, T, dt)
    x = S.square_wave(t, T, duty=2 * T1 / T)
    a_num = FS.ctfs_analysis(x, T, N, dt)
    a_ana = FS.square_wave_coeffs(T, T1, N)
    assert np.max(np.abs(a_num - a_ana)) < 1e-3


def test_ctfs_reconstruction_error_decreases_with_N():
    """More harmonics -> strictly smaller RMS error away from the jumps."""
    T, T1, dt = 2.0, 0.5, 1e-4
    t = S.time_axis(0.0, T, dt)
    x = S.square_wave(t, T, duty=2 * T1 / T)
    d = np.minimum.reduce([np.abs(t - T1), np.abs(t - (T - T1)),
                           np.abs(t - 0.0), np.abs(t - T)])
    mask = d > 0.05
    rms = []
    for n in (1, 3, 7, 15, 31, 63):
        a = FS.square_wave_coeffs(T, T1, n)
        xr = FS.ctfs_synthesis(a, T, t)
        rms.append(np.sqrt(np.mean((xr[mask] - x[mask]) ** 2)))
    assert all(np.diff(rms) < 0)          # monotone decrease
    assert rms[-1] < 1e-2                 # small at N=63


def test_gibbs_overshoot_about_nine_percent():
    """Peak overshoot near a jump tends to ~8.9% independent of large N."""
    T, T1, dt = 2.0, 0.5, 1e-4
    t = S.time_axis(0.0, T, dt)
    a = FS.square_wave_coeffs(T, T1, 199)
    xr = FS.ctfs_synthesis(a, T, t)
    assert 0.08 < (np.max(xr) - 1.0) < 0.10


def test_parseval_continuous_time():
    T, T1 = 2.0, 0.5
    dt = 1e-4
    t = S.time_axis(0.0, T, dt)
    x = S.square_wave(t, T, duty=2 * T1 / T)
    power_time = np.mean(x ** 2)
    power_freq = FS.parseval_ct(FS.square_wave_coeffs(T, T1, 3000))
    assert abs(power_time - power_freq) / power_time < 1e-3


# --------------------------------------------------------------------------- #
# Discrete-time Fourier series (exact).                                       #
# --------------------------------------------------------------------------- #
def test_dtfs_reconstruction_exact():
    """DTFS synthesis reconstructs the sequence to machine precision."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal(24)
    a = FS.dtfs_analysis(x)
    x_rec = FS.dtfs_synthesis(a).real
    assert np.max(np.abs(x_rec - x)) < 1e-12


def test_dtfs_parseval_exact():
    rng = np.random.default_rng(8)
    x = rng.standard_normal(32)
    a = FS.dtfs_analysis(x)
    assert abs(np.mean(x ** 2) - FS.parseval_dt(a)) < 1e-12


# --------------------------------------------------------------------------- #
# Continuous-time Fourier transform.                                          #
# --------------------------------------------------------------------------- #
def test_ctft_rect_is_sinc():
    dt = 2e-3
    t = S.time_axis(-15.0, 15.0, dt)
    w = np.linspace(-25, 25, 500)
    X = FT.ctft(S.rect(t, width=2.0), t, w)
    assert np.max(np.abs(X - FT.rect_ctft(w, 2.0))) < 1e-2


def test_ctft_time_shift_property():
    """A delay t0 multiplies the spectrum by e^{-j w t0}; |X| is unchanged."""
    dt = 2e-3
    t = S.time_axis(-15.0, 15.0, dt)
    w = np.linspace(-25, 25, 400)
    X0 = FT.ctft(S.rect(t, 2.0, t0=0.0), t, w)
    Xs = FT.ctft(S.rect(t, 2.0, t0=3.0), t, w)
    assert np.max(np.abs(np.abs(Xs) - np.abs(X0))) < 1e-9
    assert np.max(np.abs(Xs - X0 * np.exp(-1j * w * 3.0))) < 1e-9


def test_convolution_theorem():
    """F{x*h} = X . H (numeric)."""
    dt = 2e-3
    t = S.time_axis(-15.0, 15.0, dt)
    w = np.linspace(-20, 20, 300)
    x = S.rect(t, 2.0)
    h = S.exp_decay(t, 2.0)
    conv = np.convolve(x, h) * dt
    t_c = 2 * t[0] + dt * np.arange(len(conv))
    lhs = FT.ctft(conv, t_c, w)
    rhs = FT.ctft(x, t, w) * FT.ctft(h, t, w)
    assert np.max(np.abs(lhs - rhs)) < 1e-6


# --------------------------------------------------------------------------- #
# Discrete-time Fourier transform.                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("L", [4, 7, 11])
def test_dtft_rect_is_dirichlet(L):
    W = np.linspace(-np.pi, np.pi, 800)
    X = FT.dtft(np.ones(L), W, n0=0)
    num = np.sin(W * L / 2.0)
    den = np.sin(W / 2.0)
    dirichlet = np.where(np.abs(den) < 1e-12, float(L), num / np.where(den == 0, 1.0, den))
    ana = dirichlet * np.exp(-1j * W * (L - 1) / 2.0)
    assert np.max(np.abs(X - ana)) < 1e-9


def test_dft_matches_dtft_samples():
    """The N-point DFT equals the DTFT sampled at W = 2 pi k / N."""
    rng = np.random.default_rng(9)
    x = rng.standard_normal(16)
    Xd = FT.dft(x)
    W = 2 * np.pi * np.arange(16) / 16
    assert np.allclose(Xd, FT.dtft(x, W, n0=0), atol=1e-10)
