"""Restore the decay inside the burst to its rate outside the burst on trained weights (no retraining).

    python -m analysis.restore_decay      -> results/restore_decay.txt

Inside the true burst (+-16 samples) the transition decays at the record's mean rate outside it; the rotation, the
injection, and the step size are unchanged. Applied to the decay-only placement with its learned gate and to the
SPARC-inspired variants with an adaptive retention. Ratios are geometric means over the six interference conditions.
"""
import numpy as np

import sim
from common import SEEDS3
from common import SEEDS5
from common import device
from common import dilate
from common import interval
from common import load_run
from common import predict
from common import rmse
from common import value_range
from common import write_text

GUARD = 16
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def condition_rmse(model, ts, dev, restore=False):
    """RMSE per interference condition, with or without the restored decay."""
    out = []
    for c in sim.INTERFERED:
        fill = None
        if restore:
            fill = dilate(ts[f"{c}/burst"], GUARD)
        pred = predict(model, ts[f"{c}/x"], dev, decay_fill=fill)["pred"]
        out.append(rmse(pred - ts[f"{c}/R"]))
    return np.array(out)


def report(name, trained, restored, reference, ref_name):
    """trained, restored, reference: arrays [seed, condition]."""
    change = np.log(restored / trained).mean(1)
    gap = np.log(trained / reference).mean(1)
    closed = -change / gap
    iv = interval(change)
    say(f"{name}: restored / trained {value_range(np.exp(change))} per seed, geo {iv['geo']:.2f} "
        f"[{iv['lo']:.2f}, {iv['hi']:.2f}]; trained / {ref_name} {value_range(np.exp(gap))}; "
        f"share of the log gap closed {', '.join(f'{x:.0%}' for x in closed)} (mean {closed.mean():.0%})")


def decay_only(dev):
    say("== decay-only placement with its learned gate (runs/snr12, five seeds) against the decoupled placement")
    for snr in (12.0, 6.0, 18.0):
        ts = sim.load_or_make_testset("data", snr, 2000)
        trained = []
        restored = []
        reference = []
        for s in SEEDS5:
            model = load_run("snr12", "decay_sel", s, dev)
            trained.append(condition_rmse(model, ts, dev))
            restored.append(condition_rmse(model, ts, dev, restore=True))
            reference.append(condition_rmse(load_run("snr12", "decoupled", s, dev), ts, dev))
        report(f"test SNR {snr:g} dB", np.array(trained), np.array(restored), np.array(reference), "decoupled")


def sparc(dev):
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    for tag in ("snr12_sparc", "snrmix0-21_n10000"):
        say(f"\n== SPARC-inspired variants ({tag}, three seeds, test SNR 12 dB) against the static transition")
        static = np.array([condition_rmse(load_run(tag, "sparc_st", s, dev), ts, dev) for s in SEEDS3])
        for v in ("sparc_ro", "sparc"):
            trained = []
            restored = []
            for s in SEEDS3:
                model = load_run(tag, v, s, dev)
                trained.append(condition_rmse(model, ts, dev))
                restored.append(condition_rmse(model, ts, dev, restore=True))
            report(v, np.array(trained), np.array(restored), static, "static transition")


def main():
    dev = device()
    decay_only(dev)
    sparc(dev)
    write_text("restore_decay.txt", LINES)


if __name__ == "__main__":
    main()
