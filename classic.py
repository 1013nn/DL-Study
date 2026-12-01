"""Classical estimators and burst detectors on the fixed test records.

    python classic.py            -> runs/classic/classic_snr{0,3,...,21}_n2000.npz

Estimators: FFT peak (512 points, or 16x zero padding with interpolation), least squares (LS) on the whole record,
masked LS after the default or the tuned envelope detector, LS with the true burst blanked (oracle mask), LS on the
same record without interference, and 512-point FFT estimators after blanking with the tuned detector.
"""
import argparse
import os

import numpy as np

import sim

CFG = sim.CFG
F_LO = 500.0
F_HI = 120e3
DEFAULT_DETECTOR = {"window": 51, "factor": 2.0, "q": 25, "guard": 16}
TUNED_DETECTOR = {"window": 17, "factor": 2.0, "q": 10, "guard": 8}
ORACLE_GUARD = 16


def blackman_harris(n):
    k = np.arange(n) * 2 * np.pi / n
    return 0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)


def fft_peak(x, nfft, window, interp):
    """Frequency of the spectral peak in 0.5 to 120 kHz, optionally with log-parabolic interpolation."""
    spec = np.abs(np.fft.rfft(x * window, nfft, axis=1))
    f = np.arange(spec.shape[1]) * CFG.fs / nfft
    spec[:, (f < F_LO) | (f > F_HI)] = 0
    k = np.argmax(spec, axis=1)
    if not interp:
        return f[k]
    rows = np.arange(len(x))
    k_lo = np.clip(k - 1, 0, spec.shape[1] - 1)
    k_hi = np.clip(k + 1, 0, spec.shape[1] - 1)
    left = np.log(spec[rows, k_lo] + 1e-12)
    mid = np.log(spec[rows, k] + 1e-12)
    right = np.log(spec[rows, k_hi] + 1e-12)
    den = left - 2 * mid + right
    delta = np.where(np.abs(den) > 1e-12, 0.5 * (left - right) / den, 0.0)
    return (k + np.clip(delta, -0.5, 0.5)) * CFG.fs / nfft


def ls_cost(x, w, f, t):
    """Weighted residual of the best real sinusoid at each candidate frequency f [R, G]."""
    ph = 2 * np.pi * f[:, :, None] * t[None, None, :]
    c = np.cos(ph)
    s = np.sin(ph)
    wx = (w * x)[:, None, :]
    wb = w[:, None, :]
    cc = (wb * c * c).sum(-1)
    ss = (wb * s * s).sum(-1)
    cs = (wb * c * s).sum(-1)
    xc = (wx * c).sum(-1)
    xs = (wx * s).sum(-1)
    det = cc * ss - cs ** 2 + 1e-12
    a = (ss * xc - cs * xs) / det
    b = (cc * xs - cs * xc) / det
    return (w * x * x).sum(-1)[:, None] - (a * xc + b * xs)


def ls_estimate(x, w, chunk=100, grid=41, rounds=5):
    """LS frequency: a zero-padded weighted periodogram, then a zoomed grid search of the LS cost."""
    t = np.arange(x.shape[1]) / CFG.fs
    nfft = 8192
    f0 = fft_peak(x * w, nfft, np.ones(x.shape[1]), interp=False)
    out = np.empty(len(x))
    for i in range(0, len(x), chunk):
        xi = x[i:i + chunk].astype(np.float64)
        wi = w[i:i + chunk].astype(np.float64)
        fi = f0[i:i + chunk]
        half = 1.5 * CFG.fs / nfft
        for _ in range(rounds):
            cand = fi[:, None] + np.linspace(-half, half, grid)[None, :]
            cost = ls_cost(xi, wi, cand, t)
            fi = cand[np.arange(len(xi)), np.argmin(cost, axis=1)]
            half = 2 * (2 * half / (grid - 1))
        out[i:i + chunk] = fi
    return out


def ls_range(x, keep):
    return CFG.freq_to_range(ls_estimate(x, keep.astype(np.float64)))


def moving_average(v, w):
    """Centred moving mean with zero padding along rows (odd w)."""
    p = w // 2
    c = np.cumsum(np.pad(v.astype(np.float64), ((0, 0), (p + 1, w - 1 - p))), axis=1)
    return (c[:, w:] - c[:, :-w]) / w


def dilate(mask, g):
    """Widen a boolean mask [n, L] by g samples on each side."""
    if g <= 0:
        return mask
    c = np.cumsum(np.pad(mask.astype(np.int32), ((0, 0), (g + 1, g))), axis=1)
    return (c[:, 2 * g + 1:] - c[:, :-(2 * g + 1)]) > 0


def envelope_keep(x, window, factor, q, guard):
    """Keep mask: blank samples whose moving RMS exceeds factor times its q-th percentile, plus a guard."""
    env = np.sqrt(moving_average(x.astype(np.float64) ** 2, window))
    flagged = env > factor * np.percentile(env, q, axis=1, keepdims=True)
    return ~dilate(flagged, guard)


def gate_keep(dt, smooth, thr, guard):
    """Keep mask from a learned step size: blank where its moving mean is below thr times its 95th percentile."""
    s = moving_average(dt, smooth)
    return ~dilate(s < thr * np.percentile(s, 95, axis=1, keepdims=True), guard)


def oracle_keep(burst):
    return ~dilate(burst, ORACLE_GUARD)


def estimates(x, x_clean, burst):
    """Range estimates (m) of every classical estimator for one condition."""
    n = x.shape[1]
    x = x.astype(np.float64)
    window = blackman_harris(n)
    ones = np.ones_like(x)
    tuned = envelope_keep(x, **TUNED_DETECTOR)
    freq = {
        "fft": fft_peak(x, n, window, interp=False),
        "fft_interp": fft_peak(x, 16 * n, window, interp=True),
        "fft512_interp": fft_peak(x, n, window, interp=True),
        "blank_fft512": fft_peak(x * tuned, n, window, interp=False),
        "blank_fft512_interp": fft_peak(x * tuned, n, window, interp=True),
        "ls": ls_estimate(x, ones),
        "mask_ls": ls_estimate(x, envelope_keep(x, **DEFAULT_DETECTOR).astype(np.float64)),
        "mask_ls_tuned": ls_estimate(x, tuned.astype(np.float64)),
        "oracle_mask": ls_estimate(x, oracle_keep(burst).astype(np.float64)),
        "oracle_ls": ls_estimate(x_clean, ones),
    }
    return {k: CFG.freq_to_range(freq[k]) for k in freq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snrs", type=float, nargs="+", default=[0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0])
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("runs", "classic"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for snr in args.snrs:
        ts = sim.load_or_make_testset(args.data, snr, args.n_test)
        out = {}
        print(f"SNR {snr:g} dB")
        for c in sim.COND_NAMES:
            est = estimates(ts[f"{c}/x"], ts[f"{c}/x_clean"], ts[f"{c}/burst"])
            R = ts[f"{c}/R"].astype(np.float64)
            out[f"{c}/R"] = R
            for k in est:
                out[f"{c}/{k}"] = est[k]
            line = "  ".join(f"{k} {np.sqrt(np.mean((est[k] - R) ** 2)):7.3f}" for k in est)
            print(f"  {c:12s} {line}", flush=True)
        np.savez_compressed(os.path.join(args.out, f"classic_snr{snr:g}_n{args.n_test}.npz"), **out)


if __name__ == "__main__":
    main()
