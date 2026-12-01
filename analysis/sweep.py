"""RMSE against SNR and SIR on fresh records: classical estimators and the trained SSMs (no retraining).

    python -m analysis.sweep --workers 6      -> results/sweep.json and sweep.txt

Conditions (1000 new records each): SNR 0 to 21 dB in steps of 3 dB with the seven standard conditions; SNR 12 dB
with SIR -21 to 21 dB and a duty of 0.2 or 0.5; no interference at SNR -24 to -3 dB. Classical estimators: FFT peak,
interpolated FFT, LS, interpolated FFT and LS after blanking with the default envelope detector, LS after the tuned
detector, LS with the true burst blanked, and LS on the record without interference; and the full-record CRB.
SSMs: the five placements trained at 12 dB (five seeds) and the Mamba-style and decoupled placements trained at
6 and 18 dB (three seeds).
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

import sim
from analysis.bounds import full_crb_m
from classic import DEFAULT_DETECTOR
from classic import TUNED_DETECTOR
from classic import blackman_harris
from classic import envelope_keep
from classic import fft_peak
from classic import ls_estimate
from classic import oracle_keep
from common import SEEDS3
from common import SEEDS5
from common import device
from common import load_run
from common import predict
from common import write_json
from common import write_text

SNRS = [0, 3, 6, 9, 12, 15, 18, 21]
SIRS = [-21, -18, -15, -12, -9, -6, -3, 0, 3, 6, 9, 12, 15, 18, 21]
LOWS = [-24, -21, -18, -15, -12, -9, -6, -3]
MODELS = [("snr12", v, s) for v in ["selective", "rot_sel", "decay_sel", "decoupled", "lti"] for s in SEEDS5] + \
         [(t, v, s) for t in ["snr6", "snr18"] for v in ["selective", "decoupled"] for s in SEEDS3]
N_RECORDS = 1000


def conditions():
    """Name, SNR, SIR, duty, and seed of every sweep condition."""
    out = []
    for i in range(len(SNRS)):
        for j in range(len(sim.CONDITIONS)):
            cond = sim.CONDITIONS[j]
            out.append({"name": f"snr/{SNRS[i]}/{cond['name']}", "snr": SNRS[i], "sir": cond["sir"],
                        "duty": cond["duty"], "seed": 8_000_000 + 1000 * i + j})
    for i in range(len(SIRS)):
        for j in range(2):
            duty = [0.2, 0.5][j]
            out.append({"name": f"sir/{SIRS[i]}/d{duty}", "snr": 12, "sir": float(SIRS[i]), "duty": duty,
                        "seed": 8_100_000 + 1000 * i + j})
    for i in range(len(LOWS)):
        out.append({"name": f"low/{LOWS[i]}/clean", "snr": LOWS[i], "sir": None, "duty": None,
                    "seed": 8_200_000 + 1000 * i})
    return out


def make(cond):
    rng = np.random.default_rng(cond["seed"])
    if cond["sir"] is None:
        return sim.generate(rng, N_RECORDS, cond["snr"], p_interf=0.0)
    return sim.generate(rng, N_RECORDS, cond["snr"], sir_db=cond["sir"], duty=cond["duty"], p_interf=1.0)


def rmse_to(est, R):
    return float(np.sqrt(np.mean((np.asarray(est, np.float64) - R) ** 2)))


def classical(cond):
    d = make(cond)
    x = d["x"].astype(np.float64)
    xc = d["x_clean"].astype(np.float64)
    R = d["R"].astype(np.float64)
    burst = d["burst"]
    n = x.shape[1]
    window = blackman_harris(n)
    ones = np.ones_like(x)
    default = envelope_keep(x, **DEFAULT_DETECTOR).astype(np.float64)
    tuned = envelope_keep(x, **TUNED_DETECTOR).astype(np.float64)
    oracle = ones
    if burst.any():
        oracle = oracle_keep(burst).astype(np.float64)
    to_range = sim.CFG.freq_to_range
    est = {"fft": to_range(fft_peak(x, n, window, interp=False)),
           "fft_interp": to_range(fft_peak(x, 16 * n, window, interp=True)),
           "ls": to_range(ls_estimate(x, ones)),
           "blank_fft_interp": to_range(fft_peak(x * default, 16 * n, window, interp=True)),
           "mask_ls": to_range(ls_estimate(x, default)),
           "mask_ls_tuned": to_range(ls_estimate(x, tuned)),
           "oracle_mask_ls": to_range(ls_estimate(x, oracle)),
           "clean_ls": to_range(ls_estimate(xc, ones))}
    out = {k: rmse_to(est[k], R) for k in est}
    out["ls_outlier"] = float(np.mean(np.abs(est["ls"] - R) > 5.0))
    out["crlb"] = full_crb_m(cond["snr"])
    return {"name": cond["name"], "out": out}


def ssm(conds, dev):
    data = {c["name"]: make(c) for c in conds}
    out = {c["name"]: {} for c in conds}
    for item in MODELS:
        model = load_run(item[0], item[1], item[2], dev)
        for c in conds:
            pred = predict(model, data[c["name"]]["x"].astype(np.float32), dev, batch=500)["pred"]
            out[c["name"]][f"{item[0]}/{item[1]}/{item[2]}"] = rmse_to(pred, data[c["name"]]["R"])
        print(f"  {item[0]}/{item[1]}/{item[2]}", flush=True)
    return out


def ssm_mean(res, name, variant):
    vals = [res[name]["ssm"][k] for k in res[name]["ssm"] if k.startswith(f"snr12/{variant}/")]
    return float(np.mean(vals))


def report(res):
    lines = ["# RMSE (m) against SNR and SIR, 1000 new records per point; "
             "SSMs trained at 12 dB, mean over five seeds", ""]
    keys = ["crlb", "ls", "mask_ls", "blank_fft_interp"]
    variants = ["decay_sel", "decoupled", "selective"]
    blocks = [("no interference", [f"low/{s}/clean" for s in LOWS] + [f"snr/{s}/clean" for s in SNRS]),
              ("SIR -10 dB, duty 0.5", [f"snr/{s}/sir-10_d0.5" for s in SNRS]),
              ("SNR 12 dB, duty 0.5", [f"sir/{s}/d0.5" for s in SIRS])]
    for block in blocks:
        lines.append(f"## {block[0]}")
        lines.append("condition            " + " ".join(f"{k:>16s}" for k in keys + variants))
        for name in block[1]:
            vals = [res[name]["classic"][k] for k in keys] + [ssm_mean(res, name, v) for v in variants]
            lines.append(f"{name:20s} " + " ".join(f"{v:16.3f}" for v in vals))
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    conds = conditions()
    res = {}
    with Pool(args.workers) as pool:
        for item in pool.imap_unordered(classical, conds):
            res.setdefault(item["name"], {})["classic"] = item["out"]
            print(f"{item['name']} ({time.time() - t0:.0f} s)", flush=True)
    ssm_out = ssm(conds, device())
    for name in ssm_out:
        res[name]["ssm"] = ssm_out[name]
    write_json("sweep.json", res)
    write_text("sweep.txt", report(res))


if __name__ == "__main__":
    main()
