"""Demo 8 -- Laplace transform & second-order systems (HW20-HW21).

For the canonical second-order system H(s)=wn^2/(s^2+2 zeta wn s+wn^2), the
measured step-response overshoot and peak time (from a simulated step) match
the closed-form expressions across a range of damping ratios.  We also draw the
pole locations, which migrate from the real axis (overdamped) onto a circle of
radius wn as the system becomes underdamped.
"""

import numpy as np

from _common import savefig, save_metrics
from ss import laplace as LP


def main():
    metrics = {}
    wn = 2.0
    zetas = [0.1, 0.2, 0.3, 0.5, 0.7]
    t = np.linspace(0, 12, 6000)

    rows = []
    max_os_err = 0.0
    max_tp_err = 0.0
    for z in zetas:
        num, den = LP.second_order(wn, z)
        y = LP.step_response(num, den, t)
        # DC gain H(0)=num[-1]/den[-1]=1 is the true steady state
        os_meas, tp_meas = LP.measured_overshoot(t, y, yss=num[-1] / den[-1])
        os_th = LP.overshoot_theory(z)
        tp_th = LP.peak_time_theory(wn, z)
        max_os_err = max(max_os_err, abs(os_meas - os_th))
        max_tp_err = max(max_tp_err, abs(tp_meas - tp_th))
        rows.append((z, os_meas, os_th, tp_meas, tp_th))
    metrics["second_order_overshoot_max_abs_err"] = float(max_os_err)
    metrics["second_order_peaktime_max_abs_err"] = float(max_tp_err)
    metrics["overshoot_table"] = [
        {"zeta": z, "overshoot_meas": om, "overshoot_theory": ot,
         "tpeak_meas": tm, "tpeak_theory": tt}
        for (z, om, ot, tm, tt) in rows
    ]

    # stability of a stable vs unstable denominator
    metrics["stable_example_is_stable"] = LP.is_stable([1, 2 * 0.5 * wn, wn ** 2])
    metrics["unstable_example_is_stable"] = LP.is_stable([1, -1, 4])  # RHP roots

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for z, c in zip(zetas, plt.cm.viridis(np.linspace(0, 0.9, len(zetas)))):
        num, den = LP.second_order(wn, z)
        y = LP.step_response(num, den, t)
        ax[0].plot(t, y, color=c, lw=1.3, label=f"zeta={z}")
    ax[0].axhline(1.0, color="0.6", ls=":")
    ax[0].set_xlim(0, 12)
    ax[0].set_title("2nd-order step responses")
    ax[0].set_xlabel("t")
    ax[0].legend(fontsize=8)

    ax[1].plot([r[0] for r in rows], [r[1] for r in rows], "ko", label="measured")
    ax[1].plot([r[0] for r in rows], [r[2] for r in rows], "r-", label="theory")
    ax[1].set_title(f"overshoot vs zeta (err {max_os_err:.1e})")
    ax[1].set_xlabel("zeta")
    ax[1].set_ylabel("overshoot")
    ax[1].legend()

    for z, c in zip(zetas, plt.cm.viridis(np.linspace(0, 0.9, len(zetas)))):
        _, den = LP.second_order(wn, z)
        _, poles = LP.poles_zeros([1.0], den)
        ax[2].plot(poles.real, poles.imag, "x", color=c, ms=9)
    theta = np.linspace(np.pi / 2, 3 * np.pi / 2, 200)
    ax[2].plot(wn * np.cos(theta), wn * np.sin(theta), "0.7", ls=":")
    ax[2].axvline(0, color="0.6", lw=0.8)
    ax[2].set_title("pole loci on radius-wn arc")
    ax[2].set_xlabel("Re(s)")
    ax[2].set_ylabel("Im(s)")
    ax[2].set_aspect("equal")

    fig.suptitle("Laplace transform & 2nd-order systems (HW20-HW21)", fontweight="bold")
    savefig(fig, "08_laplace_poles.png")

    save_metrics("08_laplace_poles.json", metrics)
    for k, v in metrics.items():
        if k != "overshoot_table":
            print(f"  {k}: {v}")
    print("  overshoot table (zeta: meas/theory):")
    for r in rows:
        print(f"    zeta={r[0]}: OS {r[1]:.4f}/{r[2]:.4f}  tp {r[3]:.4f}/{r[4]:.4f}")


if __name__ == "__main__":
    main()
