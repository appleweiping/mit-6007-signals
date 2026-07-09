"""Demo 2 -- Continuous-time Fourier series (HW07).

Analyses a {0,1} square wave: numerically estimated coefficients match the
closed form a_k = sin(k w0 T1)/(k pi); the truncated synthesis error decreases
with the number of harmonics; the Gibbs overshoot at the jump settles at ~9%;
and Parseval's relation balances.
"""

import numpy as np

from _common import savefig, save_metrics
from ss import fourier_series as FS
from ss import signals as S


def main():
    metrics = {}
    T = 2.0
    T1 = 0.5           # duty = 2*T1/T = 0.5
    dt = 1e-4
    t_period = S.time_axis(0.0, T, dt)
    x = S.square_wave(t_period, T, duty=2 * T1 / T)

    # (1) numeric vs analytic coefficients --------------------------------
    N = 40
    a_num = FS.ctfs_analysis(x, T, N, dt)
    a_ana = FS.square_wave_coeffs(T, T1, N)
    coeff_err = float(np.max(np.abs(a_num - a_ana)))
    metrics["ctfs_coeff_max_abs_err_vs_analytic"] = coeff_err
    metrics["a0_dc"] = float(a_num[N].real)

    # (2) reconstruction error vs number of harmonics ---------------------
    t_fine = S.time_axis(0.0, T, dt)
    x_true = S.square_wave(t_fine, T, duty=2 * T1 / T)
    Ns = [1, 3, 7, 15, 31, 63]
    rms = []
    for n in Ns:
        a = FS.square_wave_coeffs(T, T1, n)
        xr = FS.ctfs_synthesis(a, T, t_fine)
        # exclude a neighbourhood of the two discontinuities for the RMS
        d = np.minimum(np.abs(t_fine - T1), np.abs(t_fine - (T - T1)))
        d = np.minimum(d, np.abs(t_fine - 0.0))
        d = np.minimum(d, np.abs(t_fine - T))
        m = d > 0.05
        rms.append(float(np.sqrt(np.mean((xr[m] - x_true[m]) ** 2))))
    metrics["ctfs_rms_error_by_N"] = dict(zip(map(str, Ns), rms))
    metrics["ctfs_rms_decreasing"] = bool(np.all(np.diff(rms) < 0))

    # (3) Gibbs overshoot -> ~9% ------------------------------------------
    a_big = FS.square_wave_coeffs(T, T1, 199)
    xr_big = FS.ctfs_synthesis(a_big, T, t_fine)
    overshoot = float(np.max(xr_big) - 1.0)   # signal tops out at 1
    metrics["gibbs_overshoot_fraction"] = overshoot

    # (4) Parseval --------------------------------------------------------
    power_time = float(np.mean(x_true ** 2))
    a_par = FS.square_wave_coeffs(T, T1, 2000)
    power_freq = FS.parseval_ct(a_par)
    metrics["parseval_power_time"] = power_time
    metrics["parseval_power_freq"] = power_freq
    metrics["parseval_rel_err"] = abs(power_time - power_freq) / power_time

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for n, c in zip([3, 15, 63], ["C0", "C1", "C2"]):
        a = FS.square_wave_coeffs(T, T1, n)
        ax[0].plot(t_fine, FS.ctfs_synthesis(a, T, t_fine), c, lw=1.3, label=f"N={n}")
    ax[0].plot(t_fine, x_true, "k--", lw=1, label="square")
    ax[0].set_title("Partial-sum synthesis (Gibbs)")
    ax[0].set_xlabel("t")
    ax[0].legend()

    ax[1].loglog(Ns, rms, "o-C3")
    ax[1].set_title("RMS reconstruction error vs N")
    ax[1].set_xlabel("harmonics N")
    ax[1].set_ylabel("RMS error (away from jumps)")
    ax[1].grid(True, which="both", alpha=0.3)

    ks = np.arange(-N, N + 1)
    ax[2].stem(ks, a_num.real, linefmt="C0-", markerfmt="C0.", basefmt=" ")
    ax[2].set_title(f"a_k (numeric); err vs analytic = {coeff_err:.1e}")
    ax[2].set_xlabel("k")

    fig.suptitle("Continuous-time Fourier series (HW07)", fontweight="bold")
    savefig(fig, "02_ct_fourier_series.png")

    save_metrics("02_ct_fourier_series.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
