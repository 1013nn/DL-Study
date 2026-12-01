"""Rows of the tables of the paper, read from the run summaries and the classical estimates.

    python -m analysis.tables      -> results/tables.txt
"""
import os

import numpy as np

from common import RUNS
from common import SEEDS3
from common import SEEDS5
from common import ratio_text
from common import run_rmse
from common import seed_log_ratio
from common import summary
from common import write_text
from sim import COND_NAMES

MIXED = "snrmix0-21_n10000"
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def cell(x):
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def placements_table():
    say("== test RMSE (m) at 12 dB, mean over five seeds, learned gate, time-averaged power readout")
    cl = np.load(os.path.join(RUNS, "classic", "classic_snr12_n2000.npz"))
    models = ["selective", "rot_sel", "decay_sel", "decoupled", "lti"]
    rm = {v: run_rmse("snr12", v, SEEDS5) for v in models}
    say("condition     " + "  ".join(f"{v:>9s}" for v in models) + "  masked LS")
    for j in range(len(COND_NAMES)):
        c = COND_NAMES[j]
        masked = np.sqrt(np.mean((cl[f"{c}/mask_ls"] - cl[f"{c}/R"]) ** 2))
        say(f"{c:12s}  " + "  ".join(f"{cell(rm[v][:, j].mean()):>9s}" for v in models) + f"  {masked:.2f}")
    reduction = 1 - rm["decoupled"].mean(0) / rm["selective"].mean(0)
    say(f"RMSE reduction of the decoupled over the Mamba-style placement per condition: "
        f"{np.round(100 * reduction, 1)} %")
    for v in ("selective", "decoupled"):
        dt1 = np.array([summary("snr12", v, s)["rmse_dt1"]["12"]["clean"] for s in SEEDS5]).mean()
        say(f"{v}: RMSE without interference {rm[v][:, 0].mean():.2f} m, with dt fixed at one {dt1:.2f} m")


def mamba3_table():
    say("\n== Mamba-3-inspired variants: test RMSE (m) at 12 dB, mean over three seeds (none, -20 dB / 0.5)")
    rows = [("snr12_m3", v) for v in ("m3_sel", "m3_dec", "m3_selS", "m3_decS", "m3_selA", "m3_decA")]
    rows += [("snr12", "decay_sel"), ("snr12", "decoupled")]
    for item in rows:
        r = run_rmse(item[0], item[1], SEEDS3)
        say(f"{item[1]:10s} {r[:, 0].mean():6.2f} {r[:, -1].mean():7.2f}")


def other_models_table():
    say("\n== look-ahead and other neural models: parameters, RMSE (m) at 12 dB (none, -10/0.5, -20/0.5), ratio to "
        "the causal decoupled placement; mixed-SNR training: geometric-mean RMSE and ratio at 12 dB")
    models = [("decoupled k7", "snr12", MIXED, "decoupled"),
              ("decoupled k23", "snr12_k23", MIXED + "_k23", "decoupled"),
              ("decoupled look-ahead", "snr12_k23_la16", MIXED + "_k23_la16", "decoupled"),
              ("Mamba-style k7", "snr12", MIXED, "selective"),
              ("Mamba-style look-ahead", "snr12_k23_la16", None, "selective"),
              ("1D ResNet", "snr12", MIXED, "resnet"), ("GRU", "snr12", MIXED, "gru"),
              ("Transformer", "snr12", MIXED, "tfm"), ("CNN", "snr12", MIXED, "cnn"),
              ("MLP 24, 32", "snr12", None, "mlp"), ("MLP 256, 64", None, MIXED, "mlp256")]
    ref = run_rmse("snr12", "decoupled", SEEDS3)
    ref_mixed = run_rmse(MIXED, "decoupled", SEEDS3)
    for item in models:
        parts = [f"{item[0]:24s}"]
        tag = item[1] or item[2]
        parts.append(f"{summary(tag, item[3], SEEDS3[0])['params']:>7d}")
        if item[1]:
            r = run_rmse(item[1], item[3], SEEDS3)
            m = r.mean(0)
            parts.append(f"{cell(m[0])} {cell(m[4])} {cell(m[6])}")
            parts.append(ratio_text(seed_log_ratio(r, ref)))
        if item[2]:
            r = run_rmse(item[2], item[3], SEEDS3)
            geo = np.exp(np.log(r).mean(1)).mean()
            parts.append(f"mixed {geo:.2f} m, {ratio_text(seed_log_ratio(r, ref_mixed))}")
        say(" | ".join(parts))


def sparc_table():
    say("\n== SPARC-inspired variants: test RMSE (m) at 12 dB after training at 12 dB, mean over three seeds")
    rows = [("snr12_sparc", v) for v in ("sparc", "sparc_nc", "sparc_ro", "sparc_st")]
    rows += [("snr12", "decoupled"), ("snr12", "selective")]
    for item in rows:
        r = run_rmse(item[0], item[1], SEEDS3)
        say(f"{item[1]:10s} none {r[:, 0].mean():6.2f}  -20 dB / 0.5 {r[:, -1].mean():7.2f}  "
            f"parameters {summary(item[0], item[1], SEEDS3[0])['params']}")


def main():
    placements_table()
    mamba3_table()
    other_models_table()
    sparc_table()
    write_text("tables.txt", LINES)


if __name__ == "__main__":
    main()
