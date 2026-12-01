"""Cramer-Rao bounds (CRB) for one tone and the ratios of the estimators to them.

    python -m analysis.bounds      -> results/bounds.txt

Full record: var(f) >= 12 fs^2 / ((2 pi)^2 eta N (N^2 - 1)) with eta = SNR / (0.5 / sum h^2), the noise density at
the tone relative to the per-sample noise variance (unit pass-band gain; decimation by two halves the density).
Gapped: for each record the samples outside the true burst +-16 with their original indices n replace
N (N^2 - 1) / 12 by sum (n - mean n)^2; reported as the RMS over records. Needs runs/classic (python classic.py).
"""
import os

import numpy as np

import sim
from classic import oracle_keep
from common import RUNS
from common import SEEDS5
from common import run_rmse
from common import write_text

CFG = sim.CFG
NOISE_DENSITY = 0.5 / float(np.sum(sim.LPF ** 2))
SNR = 12.0


def full_crb_m(snr_db, n=CFG.N):
    eta = 10 ** (snr_db / 10) / NOISE_DENSITY
    var_f = 12 / ((2 * np.pi) ** 2 * eta * n * (n ** 2 - 1)) * CFG.fs ** 2
    return float(np.sqrt(var_f) * CFG.freq_to_range(1.0))


def gapped_crb_m(keep, snr_db):
    """Per-record bound on the range RMSE (m) from the kept samples (keep: boolean [records, N])."""
    n = np.arange(keep.shape[1], dtype=np.float64)
    k = keep.astype(np.float64)
    mean = (k * n).sum(1) / k.sum(1)
    spread = (k * (n[None, :] - mean[:, None]) ** 2).sum(1)
    eta = 10 ** (snr_db / 10) / NOISE_DENSITY
    var_f = CFG.fs ** 2 / ((2 * np.pi) ** 2 * eta * spread)
    return np.sqrt(var_f) * CFG.freq_to_range(1.0)


def main():
    ts = sim.load_or_make_testset("data", SNR, 2000)
    cl = np.load(os.path.join(RUNS, "classic", f"classic_snr{SNR:g}_n2000.npz"))
    full = full_crb_m(SNR)
    dec = run_rmse("snr12", "decoupled", SEEDS5).mean(0)

    def est_rmse(key, c):
        return float(np.sqrt(np.mean((cl[f"{c}/{key}"] - cl[f"{c}/R"]) ** 2)))

    lines = [f"== CRB at a test SNR of {SNR:g} dB, 2000 records per condition",
             f"full-record CRB {full:.4f} m (N = {CFG.N}, noise density at the tone {NOISE_DENSITY:.3f} times the "
             "per-sample noise variance)",
             "condition    kept   gapped CRB (m)  / full   oracle-mask LS (m)  / gapped   "
             "decoupled (5 seeds) / gapped   masked LS (m)  / full"]
    for index in range(1, len(sim.COND_NAMES)):
        c = sim.COND_NAMES[index]
        keep = oracle_keep(ts[f"{c}/burst"])
        g = float(np.sqrt(np.mean(gapped_crb_m(keep, SNR) ** 2)))
        oracle = est_rmse("oracle_mask", c)
        masked = est_rmse("mask_ls", c)
        lines.append(f"{c:12s} {keep.mean():.3f}  {g:.4f}         {g / full:.2f}    {oracle:.4f}              "
                     f"{oracle / g:.2f}       {dec[index] / g:.1f}                           {masked:.4f}         "
                     f"{masked / full:.2f}")
    ls = est_rmse("ls", "clean")
    lines += ["", "== LS on the whole record without interference (the filtered, colored noise remains)",
              f"standard test records: LS {ls:.4f} m, full-record CRB {full:.4f} m, ratio {ls / full:.2f}"]
    write_text("bounds.txt", lines)


if __name__ == "__main__":
    main()
