"""Demo 3 -- Continuous-time Fourier transform (HW08, HW09).

Verifies two textbook transform pairs numerically (rectangular pulse <-> sinc,
one-sided exponential <-> 1/(a+jw)) and two properties: the time-shift theorem
(a delay multiplies the spectrum by e^{-jw t0}, leaving |X| unchanged) and the
convolution theorem (convolution in time <-> multiplication in frequency).
"""

import numpy as np

from _common import savefig, save_metrics
from ss import fourier_transform as FT
from ss import signals as S


def main():
    metrics = {}
    dt = 4e-3
    t = S.time_axis(-15.0, 15.0, dt)
    w = np.linspace(-30, 30, 700)

    # (1) rect <-> sinc ---------------------------------------------------
    width = 2.0
    x_rect = S.rect(t, width=width)
    X_num = FT.ctft(x_rect, t, w)
    X_ana = FT.rect_ctft(w, width)
    err_rect = float(np.max(np.abs(X_num - X_ana)))
    metrics["rect_ctft_max_abs_err"] = err_rect

    # (2) exp <-> 1/(a+jw) ------------------------------------------------
    a = 1.0
    x_exp = S.exp_decay(t, a)
    Xe_num = FT.ctft(x_exp, t, w)
    Xe_ana = FT.exp_ctft(w, a)
    err_exp = float(np.max(np.abs(Xe_num - Xe_ana)))
    metrics["exp_ctft_max_abs_err"] = err_exp

    # (3) time-shift property: |X| unchanged, phase = -w t0 ---------------
    t0 = 3.0
    x_shift = S.rect(t, width=width, t0=t0)
    Xs_num = FT.ctft(x_shift, t, w)
    mag_err = float(np.max(np.abs(np.abs(Xs_num) - np.abs(X_num))))
    pred = X_num * np.exp(-1j * w * t0)
    shift_err = float(np.max(np.abs(Xs_num - pred)))
    metrics["timeshift_magnitude_max_abs_err"] = mag_err
    metrics["timeshift_property_max_abs_err"] = shift_err

    # (4) convolution theorem: F{x*h} = X . H -----------------------------
    h = S.exp_decay(t, 2.0)
    conv = np.convolve(x_rect, h) * dt
    t_c = 2 * t[0] + dt * np.arange(len(conv))
    C_num = FT.ctft(conv, t_c, w)
    prod = X_num * FT.ctft(h, t, w)
    conv_thm_err = float(np.max(np.abs(C_num - prod)))
    metrics["convolution_theorem_max_abs_err"] = conv_thm_err

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(w, X_num.real, "C0", lw=2, label="numeric")
    ax[0, 0].plot(w, X_ana.real, "k--", lw=1, label="2 sin(wT1)/w")
    ax[0, 0].set_title(f"rect <-> sinc: err = {err_rect:.1e}")
    ax[0, 0].set_xlabel("w")
    ax[0, 0].legend()

    ax[0, 1].plot(w, np.abs(Xe_num), "C1", lw=2, label="numeric |X|")
    ax[0, 1].plot(w, np.abs(Xe_ana), "k--", lw=1, label="|1/(a+jw)|")
    ax[0, 1].set_title(f"exp <-> 1/(a+jw): err = {err_exp:.1e}")
    ax[0, 1].set_xlabel("w")
    ax[0, 1].legend()

    ax[1, 0].plot(w, np.angle(Xs_num), "C2", lw=2, label="phase of shifted")
    ax[1, 0].plot(w, np.angle(pred), "k--", lw=1, label="phase pred")
    ax[1, 0].set_title(f"time shift t0=3: err = {shift_err:.1e}")
    ax[1, 0].set_xlabel("w")
    ax[1, 0].legend()

    ax[1, 1].plot(w, np.abs(C_num), "C3", lw=2, label="|F{x*h}|")
    ax[1, 1].plot(w, np.abs(prod), "k--", lw=1, label="|X.H|")
    ax[1, 1].set_title(f"convolution thm: err = {conv_thm_err:.1e}")
    ax[1, 1].set_xlabel("w")
    ax[1, 1].legend()

    fig.suptitle("Continuous-time Fourier transform (HW08-HW09)", fontweight="bold")
    savefig(fig, "03_ct_fourier_transform.png")

    save_metrics("03_ct_fourier_transform.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
