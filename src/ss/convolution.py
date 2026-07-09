"""Convolution and LTI systems (Lectures 4-6, HW04-HW06).

The central fact of the course: an LTI system is completely characterised by
its impulse response, and its output is the convolution of the input with that
impulse response.  Here we implement discrete-time convolution directly from
the sum

    y[n] = sum_k x[k] h[n-k],

continuous-time convolution as its Riemann-sum limit, and LTI systems given by
linear constant-coefficient difference equations.
"""

from __future__ import annotations

import numpy as np


def dt_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full discrete-time convolution of finite sequences, from the sum formula.

    Returns a sequence of length ``len(x) + len(h) - 1`` (indices 0 ..).  This
    is written out explicitly rather than calling ``np.convolve`` so the
    definition is visible; the tests assert it agrees with ``np.convolve``.
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    nx, nh = len(x), len(h)
    y = np.zeros(nx + nh - 1)
    for n in range(nx + nh - 1):
        # overlap of x[k] and h[n-k]
        kmin = max(0, n - nh + 1)
        kmax = min(n, nx - 1)
        acc = 0.0
        for k in range(kmin, kmax + 1):
            acc += x[k] * h[n - k]
        y[n] = acc
    return y


def ct_convolve(x: np.ndarray, h: np.ndarray, dt: float) -> np.ndarray:
    """Continuous-time convolution approximated on a uniform grid.

    If ``x`` and ``h`` are samples of x(t), h(t) at spacing ``dt`` starting at
    the same t0, then ``y = ct_convolve(x, h, dt)`` samples (x * h)(t) with the
    first sample at ``2*t0`` and spacing ``dt``.  The ``dt`` factor is the width
    of each Riemann rectangle.
    """
    return dt * np.convolve(np.asarray(x, float), np.asarray(h, float))


def impulse_response_from_diffeq(b: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    """Impulse response h[0..n-1] of the LCCDE

        a[0] y[n] + a[1] y[n-1] + ... = b[0] x[n] + b[1] x[n-1] + ...

    computed by direct recursion (assuming initial rest).  ``a`` and ``b`` are
    the coefficient arrays in the same convention as ``scipy.signal.lfilter``.
    """
    b = np.asarray(b, dtype=float)
    a = np.asarray(a, dtype=float)
    b = b / a[0]
    a = a / a[0]
    x = np.zeros(n)
    x[0] = 1.0  # delta[n]
    y = np.zeros(n)
    for k in range(n):
        acc = 0.0
        for j in range(len(b)):
            if k - j >= 0:
                acc += b[j] * x[k - j]
        for j in range(1, len(a)):
            if k - j >= 0:
                acc -= a[j] * y[k - j]
        y[k] = acc
    return y


def lti_output(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Output of an LTI system: y = x convolved with impulse response h."""
    return dt_convolve(x, h)


def step_response(h: np.ndarray) -> np.ndarray:
    """Step response s[n] = running sum of the impulse response h[n]."""
    return np.cumsum(np.asarray(h, dtype=float))
