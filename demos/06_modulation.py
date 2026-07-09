"""Demo 6 -- Amplitude modulation (HW13-HW15).

DSB-SC: modulate a band-limited message onto a carrier, then coherently
demodulate and measure the recovery error.  AM-with-carrier: recover the
message with a non-coherent envelope detector.  We also show the spectrum of
the DSB signal sitting at +-f_c, and that SSB occupies half the bandwidth.
"""

import numpy as np

from _common import savefig, save_metrics
from ss import modulation as M


def main():
    metrics = {}
    fs = 20000.0
    t = np.arange(0, 0.2, 1 / fs)
    fc = 2000.0

    # band-limited message: sum of two low tones
    msg = 0.7 * np.sin(2 * np.pi * 60 * t) + 0.4 * np.sin(2 * np.pi * 140 * t)

    # (1) DSB-SC modulate + coherent demod --------------------------------
    y_dsb = M.dsb_modulate(msg, t, fc)
    rec = M.dsb_demodulate(y_dsb, t, fc, fs, cutoff=400.0)
    # ignore filter transients at the edges
    edge = 300
    a, b = msg[edge:-edge], rec[edge:-edge]
    scale = np.dot(a, b) / np.dot(b, b)          # best-fit gain (should be ~1)
    nrmse = float(np.sqrt(np.mean((a - scale * b) ** 2)) / np.sqrt(np.mean(a ** 2)))
    metrics["dsb_coherent_recovery_nrmse"] = nrmse
    metrics["dsb_recovery_gain"] = float(scale)

    # (2) AM with carrier + envelope detection ----------------------------
    y_am = M.am_modulate(msg, t, fc, m=0.5)
    env = M.envelope_detect(y_am, fs, cutoff=400.0)
    env_ac = env - np.mean(env)
    msg_n = (msg / np.max(np.abs(msg)))
    ea, eb = msg_n[edge:-edge], env_ac[edge:-edge]
    g = np.dot(ea, eb) / np.dot(eb, eb)
    env_nrmse = float(np.sqrt(np.mean((ea - g * eb) ** 2)) / np.sqrt(np.mean(ea ** 2)))
    metrics["am_envelope_recovery_nrmse"] = env_nrmse

    # (3) spectra: DSB centred at fc, SSB one-sided -----------------------
    fdsb, Sdsb = M.spectrum(y_dsb, fs)
    y_ssb = M.ssb_modulate(msg, t, fc, upper=True)
    fssb, Sssb = M.spectrum(y_ssb, fs)

    def occupied_bw(fr, S, thresh_db=-20):
        S = S / np.max(S)
        m = 20 * np.log10(S + 1e-12) > thresh_db
        f_on = fr[m]
        return float(f_on.max() - f_on.min())

    metrics["dsb_occupied_bw_hz"] = occupied_bw(fdsb, Sdsb)
    metrics["ssb_occupied_bw_hz"] = occupied_bw(fssb, Sssb)

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(t, y_dsb, color="0.7", lw=0.5)
    ax[0, 0].plot(t, msg, "k", lw=1)
    ax[0, 0].set_xlim(0, 0.05)
    ax[0, 0].set_title("DSB-SC: message rides carrier")
    ax[0, 0].set_xlabel("t (s)")

    ax[0, 1].plot(t[edge:-edge], a, "k", lw=1, label="message")
    ax[0, 1].plot(t[edge:-edge], scale * b, "C2--", lw=1, label="recovered")
    ax[0, 1].set_xlim(0, 0.05)
    ax[0, 1].set_title(f"coherent demod NRMSE={nrmse:.2e}")
    ax[0, 1].set_xlabel("t (s)")
    ax[0, 1].legend()

    ax[1, 0].plot(t, y_am, color="0.7", lw=0.5)
    ax[1, 0].plot(t, env, "C3", lw=1, label="envelope")
    ax[1, 0].set_xlim(0, 0.05)
    ax[1, 0].set_title(f"AM envelope detect NRMSE={env_nrmse:.2e}")
    ax[1, 0].set_xlabel("t (s)")
    ax[1, 0].legend()

    ax[1, 1].plot(fdsb, Sdsb / Sdsb.max(), "C0", lw=1, label="DSB")
    ax[1, 1].plot(fssb, Sssb / Sssb.max(), "C1", lw=1, label="SSB (upper)")
    ax[1, 1].axvline(fc, color="r", ls=":", label="fc")
    ax[1, 1].set_xlim(1500, 2500)
    ax[1, 1].set_title("spectra around carrier")
    ax[1, 1].set_xlabel("Hz")
    ax[1, 1].legend()

    fig.suptitle("Amplitude modulation (HW13-HW15)", fontweight="bold")
    savefig(fig, "06_modulation.png")

    save_metrics("06_modulation.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
