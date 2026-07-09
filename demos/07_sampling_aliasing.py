"""Demo 7 -- Sampling, reconstruction & aliasing (HW16-HW19).

Two quantitative checks central to the sampling theorem:

1. **Aliasing prediction.**  For a sweep of tone frequencies sampled at a fixed
   rate, the frequency of the FFT peak of the sampled signal matches the folding
   formula ``alias_frequency(f0, fs)`` exactly.

2. **Reconstruction.**  A tone sampled *above* Nyquist is recovered by sinc
   interpolation with tiny error; the same tone sampled *below* Nyquist is not
   (it reconstructs to its alias instead).
"""

import numpy as np

from _common import savefig, save_metrics
from ss import sampling as SMP


def main():
    metrics = {}
    fs = 100.0    # samples/sec

    # (1) aliasing prediction over a frequency sweep ----------------------
    dur = 4.0
    n = np.arange(0, int(dur * fs))
    tests = [10, 30, 45, 55, 70, 90, 110, 130, 190]
    rows = []
    max_err = 0.0
    for f0 in tests:
        x = np.sin(2 * np.pi * f0 * n / fs + 0.3)
        observed = SMP.fft_peak_frequency(x, fs)
        predicted = SMP.alias_frequency(f0, fs)
        err = abs(observed - predicted)
        max_err = max(max_err, err)
        rows.append((f0, predicted, observed, err))
    metrics["alias_prediction_max_abs_err_hz"] = float(max_err)
    metrics["alias_table"] = [
        {"f0": f0, "predicted": p, "observed": o} for (f0, p, o, _) in rows
    ]

    # (2) sinc reconstruction above vs below Nyquist ----------------------
    fs2 = 50.0
    f_tone = 8.0                       # below Nyquist (25 Hz): recoverable
    tc = np.linspace(0, 2.0, 8000)
    xc = np.sin(2 * np.pi * f_tone * tc)
    nt, samp = SMP.sample(tc, xc, fs2, t_start=0.0, t_end=2.0)
    tq = np.linspace(0.2, 1.8, 4000)   # avoid edge truncation of the sinc sum
    xr = SMP.sinc_interp(nt, samp, tq, fs2)
    xtrue = np.sin(2 * np.pi * f_tone * tq)
    err_ok = float(np.sqrt(np.mean((xr - xtrue) ** 2)))
    metrics["sinc_recon_rmse_above_nyquist"] = err_ok

    f_tone_bad = 42.0                  # above Nyquist -> aliases to 8 Hz
    xc_bad = np.sin(2 * np.pi * f_tone_bad * tc)
    ntb, sampb = SMP.sample(tc, xc_bad, fs2, t_start=0.0, t_end=2.0)
    xr_bad = SMP.sinc_interp(ntb, sampb, tq, fs2)
    alias = SMP.alias_frequency(f_tone_bad, fs2)
    err_vs_true = float(np.sqrt(np.mean((xr_bad - np.sin(2 * np.pi * f_tone_bad * tq)) ** 2)))
    # the reconstruction is a pure tone at the *alias* frequency: confirm via
    # the FFT peak of the densely-resampled reconstruction.
    fs_q = 1.0 / (tq[1] - tq[0])
    recon_peak_hz = SMP.fft_peak_frequency(xr_bad, fs_q)
    metrics["undersampled_alias_hz"] = float(alias)
    metrics["undersampled_rmse_vs_true"] = err_vs_true
    metrics["undersampled_recon_peak_hz"] = float(recon_peak_hz)
    metrics["undersampled_recon_matches_alias"] = bool(abs(recon_peak_hz - alias) < 0.5)

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    f0s = [r[0] for r in rows]
    preds = [r[1] for r in rows]
    obs = [r[2] for r in rows]
    ax[0].plot(f0s, preds, "k-o", label="predicted (folding)")
    ax[0].plot(f0s, obs, "rx", ms=9, label="observed (FFT peak)")
    ax[0].axvline(fs / 2, color="0.6", ls=":", label="Nyquist")
    ax[0].set_title(f"aliasing: max err {max_err:.2e} Hz")
    ax[0].set_xlabel("true tone f0 (Hz)")
    ax[0].set_ylabel("apparent f (Hz)")
    ax[0].legend()

    ax[1].plot(tq, xtrue, "k--", lw=1, label="true 8 Hz")
    ax[1].plot(tq, xr, "C2", lw=1, label="sinc recon")
    ax[1].plot(nt, samp, "C0.", ms=4)
    ax[1].set_xlim(0.2, 0.9)
    ax[1].set_title(f"above Nyquist: RMSE {err_ok:.1e}")
    ax[1].set_xlabel("t (s)")
    ax[1].legend()

    ax[2].plot(tq, np.sin(2 * np.pi * f_tone_bad * tq), color="0.7", lw=0.6,
               label="true 42 Hz")
    ax[2].plot(tq, xr_bad, "C3", lw=1.2, label="recon (aliased)")
    ax[2].plot(ntb, sampb, "C0.", ms=4)
    ax[2].set_xlim(0.2, 0.9)
    ax[2].set_title(f"under-sampled -> {alias:.0f} Hz alias")
    ax[2].set_xlabel("t (s)")
    ax[2].legend()

    fig.suptitle("Sampling, reconstruction & aliasing (HW16-HW19)", fontweight="bold")
    savefig(fig, "07_sampling_aliasing.png")

    save_metrics("07_sampling_aliasing.json", metrics)
    for k, v in metrics.items():
        if k != "alias_table":
            print(f"  {k}: {v}")
    print("  alias_table (f0 -> predicted / observed):")
    for r in rows:
        print(f"    {r[0]:5.1f} -> {r[1]:5.1f} / {r[2]:5.1f}")


if __name__ == "__main__":
    main()
