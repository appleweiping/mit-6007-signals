"""Demo 4 -- Discrete-time Fourier series & transform (HW10, HW11).

The DTFS of an N-periodic signal has exactly N coefficients and synthesis is
*exact* (no Gibbs), which we confirm to machine precision.  Parseval's relation
for the DTFS balances.  We also evaluate the DTFT of a length-L rectangular
pulse and check it against the closed-form Dirichlet kernel
sin(WL/2)/sin(W/2) . e^{-jW(L-1)/2}.
"""

import numpy as np

from _common import savefig, save_metrics
from ss import fourier_series as FS
from ss import fourier_transform as FT


def main():
    metrics = {}

    # (1) DTFS exact reconstruction ---------------------------------------
    N = 16
    n = np.arange(N)
    x = np.cos(2 * np.pi * 3 * n / N) + 0.5 * np.sin(2 * np.pi * 5 * n / N) + 0.2
    a = FS.dtfs_analysis(x)
    x_rec = FS.dtfs_synthesis(a).real
    recon_err = float(np.max(np.abs(x_rec - x)))
    metrics["dtfs_reconstruction_max_abs_err"] = recon_err

    # (2) Parseval (DT) ---------------------------------------------------
    power_time = float(np.mean(x ** 2))
    power_freq = FS.parseval_dt(a)
    metrics["dtfs_parseval_power_time"] = power_time
    metrics["dtfs_parseval_power_freq"] = power_freq
    metrics["dtfs_parseval_rel_err"] = abs(power_time - power_freq) / power_time

    # (3) DTFT of a rectangular pulse vs Dirichlet kernel -----------------
    L = 7
    pulse = np.ones(L)
    W = np.linspace(-np.pi, np.pi, 1024)
    X = FT.dtft(pulse, W, n0=0)
    # closed form (aszero-safe): sin(WL/2)/sin(W/2) e^{-jW(L-1)/2}
    num = np.sin(W * L / 2.0)
    den = np.sin(W / 2.0)
    dirichlet = np.where(np.abs(den) < 1e-12, float(L),
                         num / np.where(den == 0, 1.0, den))
    Xana = dirichlet * np.exp(-1j * W * (L - 1) / 2.0)
    err_dtft = float(np.max(np.abs(X - Xana)))
    metrics["dtft_rect_vs_dirichlet_max_abs_err"] = err_dtft

    # --- figure ----------------------------------------------------------
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].stem(n, x, linefmt="C0-", markerfmt="C0.", basefmt=" ", label="x[n]")
    ax[0].plot(n, x_rec, "rx", label="synth")
    ax[0].set_title(f"DTFS exact recon: err = {recon_err:.1e}")
    ax[0].set_xlabel("n")
    ax[0].legend()

    ax[1].stem(np.arange(N), np.abs(a), linefmt="C1-", markerfmt="C1.", basefmt=" ")
    ax[1].set_title("|a_k| (DTFS coefficients)")
    ax[1].set_xlabel("k")

    ax[2].plot(W, np.abs(X), "C2", lw=2, label="|DTFT| numeric")
    ax[2].plot(W, np.abs(Xana), "k--", lw=1, label="|Dirichlet|")
    ax[2].set_title(f"rect DTFT: err = {err_dtft:.1e}")
    ax[2].set_xlabel("W (rad/sample)")
    ax[2].legend()

    fig.suptitle("Discrete-time Fourier series & transform (HW10-HW11)", fontweight="bold")
    savefig(fig, "04_dt_fourier.png")

    save_metrics("04_dt_fourier.json", metrics)
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
