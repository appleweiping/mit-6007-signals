"""Sampling & aliasing -- the folding prediction and reconstruction (HW16-HW19)."""

import numpy as np
import pytest

from ss import sampling as SMP


@pytest.mark.parametrize("f0,fs,expected", [
    (10, 100, 10),      # well below Nyquist
    (45, 100, 45),      # just below Nyquist
    (55, 100, 45),      # just above -> folds to 45
    (70, 100, 30),
    (90, 100, 10),
    (110, 100, 10),     # > fs -> wraps then folds
    (130, 100, 30),
    (190, 100, 10),
    (150, 100, 50),     # exactly Nyquist
])
def test_alias_frequency_formula(f0, fs, expected):
    assert SMP.alias_frequency(f0, fs) == pytest.approx(expected)


@pytest.mark.parametrize("f0", [7, 23, 41, 58, 77, 96, 133])
def test_alias_prediction_matches_fft_peak(f0):
    """The folding formula predicts exactly where the FFT peak lands."""
    fs = 100.0
    n = np.arange(int(4 * fs))
    x = np.sin(2 * np.pi * f0 * n / fs + 0.7)
    observed = SMP.fft_peak_frequency(x, fs)
    predicted = SMP.alias_frequency(f0, fs)
    assert abs(observed - predicted) < 0.5


def test_sinc_reconstruction_above_nyquist():
    """A tone sampled above Nyquist is recovered by sinc interpolation."""
    fs = 50.0
    f = 8.0
    tc = np.linspace(0, 2.0, 8000)
    xc = np.sin(2 * np.pi * f * tc)
    nt, samp = SMP.sample(tc, xc, fs, 0.0, 2.0)
    tq = np.linspace(0.2, 1.8, 3000)
    xr = SMP.sinc_interp(nt, samp, tq, fs)
    assert np.sqrt(np.mean((xr - np.sin(2 * np.pi * f * tq)) ** 2)) < 1e-2


def test_undersampling_reconstructs_to_alias():
    """A 42 Hz tone sampled at 50 Hz reconstructs as its 8 Hz alias."""
    fs = 50.0
    f = 42.0
    tc = np.linspace(0, 2.0, 8000)
    xc = np.sin(2 * np.pi * f * tc)
    nt, samp = SMP.sample(tc, xc, fs, 0.0, 2.0)
    tq = np.linspace(0.2, 1.8, 4000)
    xr = SMP.sinc_interp(nt, samp, tq, fs)
    # far from the true 42 Hz tone ...
    assert np.sqrt(np.mean((xr - np.sin(2 * np.pi * f * tq)) ** 2)) > 0.5
    # ... but its dominant frequency is the predicted alias
    fs_q = 1.0 / (tq[1] - tq[0])
    assert abs(SMP.fft_peak_frequency(xr, fs_q) - SMP.alias_frequency(f, fs)) < 0.5


def test_sample_rate_validation():
    with pytest.raises(ValueError):
        SMP.alias_frequency(10, 0)
