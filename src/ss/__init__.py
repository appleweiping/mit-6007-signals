"""ss -- a small Signals & Systems library.

An independent, from-scratch implementation of the core computational tools
behind MIT RES.6-007 (6.007) *Signals and Systems* (Oppenheim). Every routine
here is written to match the analytic results developed in the course problem
sets, and is exercised by the tests in ``tests/`` and the demos in ``demos/``.

Modules
-------
signals            elementary continuous- and discrete-time signals
convolution        CT/DT convolution and LTI-system tools
fourier_series     continuous- and discrete-time Fourier series (analysis/synthesis)
fourier_transform  numeric CTFT, DTFT and DFT with correct scaling
sampling           ideal sampling, sinc reconstruction, aliasing prediction
modulation         DSB / AM / SSB modulation and coherent/envelope demodulation
laplace            Laplace-domain pole/zero analysis, 2nd-order CT systems
ztransform         z-domain analysis, CT->DT filter mapping, Butterworth design
feedback           feedback interconnections and the inverted-pendulum problem
"""

from . import (  # noqa: F401
    signals,
    convolution,
    fourier_series,
    fourier_transform,
    sampling,
    modulation,
    laplace,
    ztransform,
    feedback,
)

__all__ = [
    "signals",
    "convolution",
    "fourier_series",
    "fourier_transform",
    "sampling",
    "modulation",
    "laplace",
    "ztransform",
    "feedback",
]
