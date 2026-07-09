"""Demo 1 -- Convolution & LTI systems (HW04-HW06).

Shows (1) DT convolution from the sum formula agreeing with numpy, (2) CT
convolution of two rectangular pulses producing the expected triangle, (3) the
step response of a one-sided exponential system matching its closed form, and
(4) the impulse response of a difference equation matching scipy's lfilter.
"""

import numpy as np
from scipy.signal import lfilter

from _common import savefig, save_metrics
from ss import convolution as C
from ss import signals as S


def main():
    metrics = {}

    # (1) DT convolution vs numpy -----------------------------------------
    rng = np.random.default_rng(0)
    x = rng.standard_normal(40)
    h = rng.standard_normal(25)
    y_mine = C.dt_convolve(x, h)
    y_np = np.convolve(x, h)
    err_dt = float(np.max(np.abs(y_mine - y_np)))
    metrics["dt_convolution_max_abs_err_vs_numpy"] = err_dt

    # (2) CT convolution of two unit rects -> triangle --------------------
    dt = 0.001
    t = S.time_axis(-1.0, 3.0, dt)
    p = S.rect(t, width=1.0, t0=0.5)          # 1 on (0,1)
    y_ct = C.ct_convolve(p, p, dt)
    t_y = 2 * t[0] + dt * np.arange(len(y_ct))
    # analytic triangle: peak 1.0 at t = 1.0, support (0,2)
    tri = np.clip(1.0 - np.abs(t_y - 1.0), 0.0, None)
    err_ct = float(np.max(np.abs(y_ct - tri)))
    metrics["ct_rect_conv_triangle_max_abs_err"] = err_ct
    metrics["ct_triangle_peak"] = float(np.max(y_ct))

    # (3) exponential system step response --------------------------------
    a = 1.5
    h_exp = S.exp_decay(t, a) * dt      # kernel weight includes dt for CT conv
    step = S.unit_step(t)
    s_num = np.convolve(step, S.exp_decay(t, a)) * dt
    t_s = 2 * t[0] + dt * np.arange(len(s_num))
    s_ana = np.where(t_s >= 0, (1.0 - np.exp(-a * t_s)) / a, 0.0)
    mask = (t_s >= 0) & (t_s <= 2.0)
    err_step = float(np.max(np.abs(s_num[mask] - s_ana[mask])))
    metrics["exp_system_step_max_abs_err"] = err_step

    # (4) difference-equation impulse response vs lfilter -----------------
    b = [1.0, -0.5]
    aa = [1.0, -0.8, 0.15]
    n = 40
    h_mine = C.impulse_response_from_diffeq(b, aa, n)
    imp = np.zeros(n)
    imp[0] = 1.0
    h_scipy = lfilter(b, aa, imp)
    err_diffeq = float(np.max(np.abs(h_mine - h_scipy)))
    metrics["diffeq_impulse_max_abs_err_vs_lfilter"] = err_diffeq

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].stem(y_mine, linefmt="C0-", markerfmt="C0.", basefmt=" ")
    ax[0, 0].set_title(f"DT conv: max|mine-numpy| = {err_dt:.1e}")
    ax[0, 0].set_xlabel("n")

    ax[0, 1].plot(t_y, y_ct, "C1", lw=2, label="numeric")
    ax[0, 1].plot(t_y, tri, "k--", lw=1, label="triangle (analytic)")
    ax[0, 1].set_title(f"rect * rect -> triangle: err = {err_ct:.1e}")
    ax[0, 1].set_xlabel("t")
    ax[0, 1].legend()

    ax[1, 0].plot(t_s, s_num, "C2", lw=2, label="numeric")
    ax[1, 0].plot(t_s, s_ana, "k--", lw=1, label=r"$(1-e^{-at})/a$")
    ax[1, 0].set_xlim(-0.5, 3)
    ax[1, 0].set_title(f"exp-system step: err = {err_step:.1e}")
    ax[1, 0].set_xlabel("t")
    ax[1, 0].legend()

    ax[1, 1].stem(h_mine, linefmt="C3-", markerfmt="C3.", basefmt=" ")
    ax[1, 1].set_title(f"diff-eq impulse resp: err vs lfilter = {err_diffeq:.1e}")
    ax[1, 1].set_xlabel("n")

    fig.suptitle("Convolution & LTI systems (HW04-HW06)", fontweight="bold")
    savefig(fig, "01_convolution_lti.png")

    save_metrics("01_convolution_lti.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
