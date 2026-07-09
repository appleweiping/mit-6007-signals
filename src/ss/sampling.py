"""Sampling, reconstruction and aliasing (Lectures 16-19; HW16-HW19).

The sampling theorem: a signal band-limited to |w| < w_M can be recovered from
samples taken at rate w_s > 2 w_M by ideal (sinc) interpolation.  When
w_s <= 2 w_M, higher frequencies *alias* down into the baseband.

``alias_frequency`` implements the folding rule that predicts exactly where a
pure tone lands after sampling; ``sinc_interp`` performs band-limited
reconstruction.  These are the two things the tests check quantitatively.
"""

from __future__ import annotations

import numpy as np


def sample(t_cont: np.ndarray, x_cont: np.ndarray, fs: float, t_start: float = 0.0,
           t_end: float | None = None):
    """Resample a densely-defined CT signal at rate ``fs`` (samples/sec).

    Returns ``(n_times, samples)`` where ``n_times`` are the sample instants.
    """
    t_cont = np.asarray(t_cont, dtype=float)
    x_cont = np.asarray(x_cont, dtype=float)
    if t_end is None:
        t_end = t_cont[-1]
    ts = 1.0 / fs
    n_times = np.arange(t_start, t_end, ts)
    samples = np.interp(n_times, t_cont, x_cont)
    return n_times, samples


def alias_frequency(f0: float, fs: float) -> float:
    """Apparent (baseband) frequency of a real tone ``f0`` sampled at ``fs``.

    A real sinusoid at f0 appears, after sampling, at the frequency obtained by
    folding f0 into [0, fs/2]: reduce modulo fs, then reflect about fs/2.  This
    is the exact prediction the aliasing test checks against an FFT peak.
    """
    if fs <= 0:
        raise ValueError("sampling rate must be positive")
    f = abs(f0) % fs
    if f > fs / 2.0:
        f = fs - f
    return f


def sinc_interp(n_times: np.ndarray, samples: np.ndarray, t_query: np.ndarray,
                fs: float) -> np.ndarray:
    """Ideal band-limited (Whittaker-Shannon) reconstruction.

        x_r(t) = sum_n x[n] sinc((t - n*Ts)/Ts),   Ts = 1/fs.

    Reconstructs the CT signal at the times ``t_query`` from uniform samples
    ``samples`` taken at instants ``n_times``.
    """
    n_times = np.asarray(n_times, dtype=float)
    samples = np.asarray(samples, dtype=float)
    t_query = np.asarray(t_query, dtype=float)
    ts = 1.0 / fs
    # matrix of sinc kernels: rows = query times, cols = sample instants
    arg = (t_query[:, None] - n_times[None, :]) / ts
    return np.sinc(arg) @ samples


def fft_peak_frequency(samples: np.ndarray, fs: float) -> float:
    """Frequency (Hz) of the dominant spectral peak of a real signal."""
    samples = np.asarray(samples, dtype=float)
    N = len(samples)
    spec = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    # ignore the DC bin so a small offset does not dominate
    k = 1 + int(np.argmax(spec[1:]))
    return float(freqs[k])
