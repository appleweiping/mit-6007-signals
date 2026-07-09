"""Demo 9 -- z-transform, filter mapping & Butterworth (HW22-HW24).

Verifies the analog Butterworth prototype against its defining maximally-flat
magnitude-squared response, maps a continuous-time filter to discrete time with
the bilinear transform and confirms the mapping preserves stability (all poles
inside the unit circle) and the -3 dB cutoff, and draws the digital pole/zero
diagram.
"""

import numpy as np
from scipy.signal import freqs, freqz

from _common import savefig, save_metrics
from ss import ztransform as Z


def main():
    metrics = {}

    # (1) analog Butterworth vs analytic |H|^2 ----------------------------
    N = 4
    wc = 2 * np.pi * 1.0      # 1 Hz cutoff (rad/s)
    bs, as_ = Z.butter_analog(N, wc)
    w = np.linspace(0, 6 * wc, 2000)
    _, H = freqs(bs, as_, worN=w)
    mag2 = np.abs(H) ** 2
    mag2_ana = Z.butter_mag_squared(w, wc, N)
    err_butter = float(np.max(np.abs(mag2 - mag2_ana)))
    metrics["butterworth_mag2_max_abs_err"] = err_butter
    # -3 dB point: |H|^2 = 0.5 at w = wc
    idx_c = int(np.argmin(np.abs(w - wc)))
    metrics["butterworth_mag2_at_cutoff"] = float(mag2[idx_c])

    # (2) bilinear CT->DT mapping preserves stability ---------------------
    fs = 10.0
    bz, az = Z.bilinear(bs, as_, fs)
    metrics["digital_butter_is_stable"] = Z.is_stable_z(az)
    z_zeros, z_poles = Z.poles_zeros_z(bz, az)
    metrics["max_pole_radius"] = float(np.max(np.abs(z_poles)))

    # (3) digital -3 dB point near the warped cutoff ----------------------
    Wd, Hd = freqz(bz, az, worN=4096)
    fd = Wd / (2 * np.pi) * fs
    magd_db = 20 * np.log10(np.abs(Hd) + 1e-15)
    i3 = int(np.argmin(np.abs(magd_db - (-3.0103))))
    metrics["digital_minus3dB_freq_hz"] = float(fd[i3])
    # bilinear pre-warp maps analog wc to digital f' = (fs/pi) atan(wc/(2 fs))
    f_prewarp = fs / np.pi * np.arctan(wc / (2 * fs))
    metrics["digital_prewarp_predicted_hz"] = float(f_prewarp)
    metrics["digital_cutoff_pred_err_hz"] = float(abs(fd[i3] - f_prewarp))

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(w / (2 * np.pi), mag2, "C0", lw=2, label="scipy |H|^2")
    ax[0].plot(w / (2 * np.pi), mag2_ana, "k--", lw=1, label="1/(1+(w/wc)^2N)")
    ax[0].axhline(0.5, color="r", ls=":")
    ax[0].set_title(f"analog Butterworth N={N}: err {err_butter:.1e}")
    ax[0].set_xlabel("Hz")
    ax[0].legend()

    ax[1].plot(fd, magd_db, "C1", lw=2)
    ax[1].axhline(-3.0103, color="r", ls=":", label="-3 dB")
    ax[1].axvline(f_prewarp, color="0.5", ls=":", label="pre-warp fc")
    ax[1].set_xlim(0, fs / 2)
    ax[1].set_ylim(-80, 5)
    ax[1].set_title("digital Butterworth (bilinear)")
    ax[1].set_xlabel("Hz")
    ax[1].legend()

    th = np.linspace(0, 2 * np.pi, 200)
    ax[2].plot(np.cos(th), np.sin(th), "0.7", ls=":")
    ax[2].plot(z_poles.real, z_poles.imag, "rx", ms=10, label="poles")
    ax[2].plot(z_zeros.real, z_zeros.imag, "bo", mfc="none", ms=8, label="zeros")
    ax[2].set_aspect("equal")
    ax[2].set_title(f"z-plane (max |pole|={metrics['max_pole_radius']:.3f})")
    ax[2].set_xlabel("Re(z)")
    ax[2].set_ylabel("Im(z)")
    ax[2].legend()

    fig.suptitle("z-transform, filter mapping & Butterworth (HW22-HW24)", fontweight="bold")
    savefig(fig, "09_ztransform.png")

    save_metrics("09_ztransform.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
