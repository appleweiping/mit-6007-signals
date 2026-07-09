"""Amplitude modulation -- recovery and bandwidth checks (HW13-HW15)."""

import numpy as np

from ss import modulation as M


def _message(t):
    return 0.7 * np.sin(2 * np.pi * 60 * t) + 0.4 * np.sin(2 * np.pi * 140 * t)


def test_dsb_coherent_recovery():
    """Coherent demodulation recovers the DSB-SC message with small NRMSE."""
    fs = 20000.0
    t = np.arange(0, 0.2, 1 / fs)
    fc = 2000.0
    msg = _message(t)
    y = M.dsb_modulate(msg, t, fc)
    rec = M.dsb_demodulate(y, t, fc, fs, cutoff=400.0)
    edge = 400
    a, b = msg[edge:-edge], rec[edge:-edge]
    g = np.dot(a, b) / np.dot(b, b)
    nrmse = np.sqrt(np.mean((a - g * b) ** 2)) / np.sqrt(np.mean(a ** 2))
    assert nrmse < 0.02
    assert abs(g - 1.0) < 0.05


def test_am_envelope_recovery():
    """Envelope detection recovers the AM message shape (correlation ~ 1)."""
    fs = 20000.0
    t = np.arange(0, 0.2, 1 / fs)
    fc = 2000.0
    msg = _message(t)
    y = M.am_modulate(msg, t, fc, m=0.5)
    env = M.envelope_detect(y, fs, cutoff=400.0)
    edge = 400
    a = msg[edge:-edge]
    b = env[edge:-edge] - np.mean(env[edge:-edge])
    corr = np.corrcoef(a, b)[0, 1]
    assert corr > 0.98


def test_dsb_spectrum_centered_at_carrier():
    """DSB-SC has no energy at DC and a spectral peak near +-f_c."""
    fs = 20000.0
    t = np.arange(0, 0.4, 1 / fs)
    fc = 2000.0
    y = M.dsb_modulate(_message(t), t, fc)
    fr, S = M.spectrum(y, fs)
    peak_f = fr[1 + int(np.argmax(S[1:]))]
    # peak sits at fc +- message tone (1860..2140); definitely within 300 Hz
    assert abs(peak_f - fc) < 300


def test_ssb_uses_less_bandwidth_than_dsb():
    """Single sideband occupies less bandwidth than double sideband."""
    fs = 20000.0
    t = np.arange(0, 0.4, 1 / fs)
    fc = 2000.0
    msg = _message(t)
    fdsb, Sdsb = M.spectrum(M.dsb_modulate(msg, t, fc), fs)
    fssb, Sssb = M.spectrum(M.ssb_modulate(msg, t, fc, upper=True), fs)

    def bw(fr, S):
        S = S / S.max()
        on = fr[20 * np.log10(S + 1e-12) > -20]
        return on.max() - on.min()

    assert bw(fssb, Sssb) < 0.75 * bw(fdsb, Sdsb)
