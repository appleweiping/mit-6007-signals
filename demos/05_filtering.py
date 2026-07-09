"""Demo 5 -- Filtering & frequency response (HW12).

The frequency response of an LTI system is the DTFT of its impulse response.
We compute the response of an L-point moving-average filter in closed form
(a Dirichlet-kernel low-pass) and confirm it against scipy's freqz; then design
a windowed-sinc low-pass FIR and use it to pull a 5 Hz tone out of a signal
buried in a 60 Hz tone plus noise, reporting the achieved attenuation.
"""

import numpy as np
from scipy.signal import firwin, freqz, lfilter

from _common import savefig, save_metrics
from ss import ztransform as Z


def main():
    metrics = {}

    # (1) moving-average frequency response -------------------------------
    L = 8
    b = np.ones(L) / L
    W = np.linspace(0, np.pi, 512)
    H_mine = Z.dt_frequency_response(b, [1.0], W)
    _, H_scipy = freqz(b, [1.0], worN=W)
    err_ma = float(np.max(np.abs(H_mine - H_scipy)))
    metrics["moving_avg_freqresp_max_abs_err_vs_freqz"] = err_ma
    metrics["moving_avg_dc_gain"] = float(np.abs(H_mine[0]))

    # (2) windowed-sinc low-pass pulling a tone out of noise --------------
    fs = 1000.0
    t = np.arange(0, 2.0, 1 / fs)
    clean = np.sin(2 * np.pi * 5 * t)                      # wanted 5 Hz
    interfere = 0.8 * np.sin(2 * np.pi * 60 * t)           # 60 Hz interferer
    rng = np.random.default_rng(1)
    noisy = clean + interfere + 0.3 * rng.standard_normal(t.size)

    taps = firwin(numtaps=201, cutoff=15.0, fs=fs)         # LP cutoff 15 Hz
    filt = lfilter(taps, [1.0], noisy)

    def band_power(sig, f_lo, f_hi):
        spec = np.abs(np.fft.rfft(sig))
        fr = np.fft.rfftfreq(sig.size, 1 / fs)
        m = (fr >= f_lo) & (fr <= f_hi)
        return float(np.sum(spec[m] ** 2))

    p60_before = band_power(noisy, 55, 65)
    p60_after = band_power(filt, 55, 65)
    atten_db = 10 * np.log10(p60_before / p60_after)
    metrics["interferer_60hz_attenuation_dB"] = float(atten_db)

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(W, np.abs(H_mine), "C0", lw=2, label="mine")
    ax[0].plot(W, np.abs(H_scipy), "k--", lw=1, label="freqz")
    ax[0].set_title(f"{L}-pt moving avg |H|: err={err_ma:.1e}")
    ax[0].set_xlabel("W (rad/sample)")
    ax[0].legend()

    wfir, hfir = freqz(taps, [1.0], worN=1024, fs=fs)
    ax[1].plot(wfir, 20 * np.log10(np.abs(hfir) + 1e-12), "C1")
    ax[1].axvline(60, color="r", ls=":", label="60 Hz")
    ax[1].set_xlim(0, 120)
    ax[1].set_ylim(-90, 5)
    ax[1].set_title("windowed-sinc LP (cutoff 15 Hz)")
    ax[1].set_xlabel("Hz")
    ax[1].legend()

    ax[2].plot(t, noisy, color="0.7", lw=0.6, label="noisy")
    ax[2].plot(t, clean, "k--", lw=1, label="clean 5 Hz")
    ax[2].plot(t, filt, "C2", lw=1.2, label="filtered")
    ax[2].set_xlim(0, 0.6)
    ax[2].set_title(f"60 Hz attenuated {atten_db:.1f} dB")
    ax[2].set_xlabel("t (s)")
    ax[2].legend()

    fig.suptitle("Filtering & frequency response (HW12)", fontweight="bold")
    savefig(fig, "05_filtering.png")

    save_metrics("05_filtering.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
