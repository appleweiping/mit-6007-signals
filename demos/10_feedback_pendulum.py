"""Demo 10 -- Feedback & the inverted pendulum (HW25-HW26).

The open-loop inverted pendulum has a right-half-plane pole (s=+sqrt(g/L)), so
it is unstable -- it falls.  A PD feedback controller moves both closed-loop
poles into the left-half plane, and a direct time-domain simulation shows the
tilt angle driven back to zero.  We report the open- and closed-loop poles and
the settling behaviour.
"""

import numpy as np

from _common import savefig, save_metrics
from ss import feedback as FB


def main():
    metrics = {}
    m, L, g = 0.5, 0.8, 9.81

    # (1) open-loop poles: one in the RHP ---------------------------------
    ol = FB.pendulum_open_loop_poles(m, L, g)
    metrics["open_loop_poles"] = [complex(p).__repr__() for p in ol]
    metrics["open_loop_unstable"] = bool(np.any(np.real(ol) > 0))

    # (2) PD controller places both poles in the LHP ----------------------
    Kp, Kd = 12.0, 4.0
    cl = FB.pendulum_closed_loop_poles(m, L, Kp, Kd, g)
    metrics["closed_loop_poles"] = [complex(p).__repr__() for p in cl]
    metrics["closed_loop_stable"] = bool(np.all(np.real(cl) < 0))

    # (3) simulate: initial tilt driven to zero ---------------------------
    theta0 = 0.25  # rad (~14 deg)
    tt, th, thd = FB.simulate_pendulum_pd(m, L, Kp, Kd, theta0,
                                          tspan=(0, 6), g=g)
    final_abs = float(np.abs(th[-1]))
    # 2% settling time relative to the initial displacement
    thr = 0.02 * abs(theta0)
    settled = np.where(np.abs(th) <= thr)[0]
    t_settle = float(tt[settled[0]]) if settled.size else float("nan")
    metrics["initial_angle_rad"] = theta0
    metrics["final_angle_abs_rad"] = final_abs
    metrics["settling_time_2pct_s"] = t_settle

    # (4) unity-feedback closed-loop of a first-order plant (Lecture 25) ---
    #     G(s)=K/(s+1); T(s)=K/(s+1+K) -> faster, DC gain K/(1+K)
    K = 9.0
    num_t, den_t = FB.closed_loop_tf([K], [1, 1])
    metrics["unity_fb_closed_loop_den"] = [float(c) for c in np.asarray(den_t, float)]
    metrics["unity_fb_dc_gain"] = float(num_t[-1] / den_t[-1])

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(ol.real, ol.imag, "rx", ms=12, label="open loop")
    ax[0].plot(cl.real, cl.imag, "go", ms=9, mfc="none", label="closed loop")
    ax[0].axvline(0, color="0.6", lw=0.8)
    ax[0].set_title("pendulum poles: RHP -> LHP")
    ax[0].set_xlabel("Re(s)")
    ax[0].set_ylabel("Im(s)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(tt, np.degrees(th), "C0", lw=1.6)
    ax[1].axhline(0, color="0.6", lw=0.8)
    if np.isfinite(t_settle):
        ax[1].axvline(t_settle, color="r", ls=":", label=f"settle {t_settle:.2f}s")
        ax[1].legend()
    ax[1].set_title(f"stabilised: theta(6s)={np.degrees(final_abs):.2e} deg")
    ax[1].set_xlabel("t (s)")
    ax[1].set_ylabel("theta (deg)")

    ax[2].plot(np.degrees(th), np.degrees(thd), "C2", lw=1.2)
    ax[2].plot(np.degrees(theta0), 0, "ko", label="start")
    ax[2].plot(0, 0, "r*", ms=12, label="target")
    ax[2].set_title("phase portrait -> origin")
    ax[2].set_xlabel("theta (deg)")
    ax[2].set_ylabel("theta_dot (deg/s)")
    ax[2].legend()

    fig.suptitle("Feedback & the inverted pendulum (HW25-HW26)", fontweight="bold")
    savefig(fig, "10_feedback_pendulum.png")

    save_metrics("10_feedback_pendulum.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
