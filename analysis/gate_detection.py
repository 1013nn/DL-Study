"""Is the learned step size a burst detector? Sample-level ROC AUC (no retraining).

    python -m analysis.gate_detection      -> results/gate_detection.txt

Score of the step size: minus its moving mean over 33 samples, divided by the record's 95th percentile. Score of
the envelope: moving RMS over 17 samples divided by its 10th percentile. Positives are burst samples, negatives the
samples outside the burst +-16 (the ring between is left out), pooled over the first 1000 test records of each
interference condition at a test SNR of 12 dB. Weights: runs/snr12, three seeds.
"""
import numpy as np

import sim
from classic import dilate
from classic import moving_average
from common import SEEDS3
from common import device
from common import load_run
from common import md_table
from common import predict
from common import write_text

PLACEMENTS = ["selective", "decoupled", "decay_sel", "rot_sel"]
N_TEST = 1000


def auc(score, burst):
    """ROC AUC of score for burst samples against samples outside the burst +-16."""
    neg = ~dilate(burst, 16)
    s = np.concatenate([score[burst], score[neg]])
    y = np.concatenate([np.ones(burst.sum()), np.zeros(neg.sum())])
    rank = np.empty(len(s))
    rank[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((rank[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gate_score(dt, smooth=33):
    s = moving_average(dt, smooth)
    return -s / np.percentile(s, 95, axis=1, keepdims=True)


def envelope_score(x, window=17):
    env = np.sqrt(moving_average(x.astype(np.float64) ** 2, window))
    return env / np.percentile(env, 10, axis=1, keepdims=True)


def main():
    dev = device()
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    models = {v: [load_run("snr12", v, s, dev) for s in SEEDS3] for v in PLACEMENTS}
    rows = []
    means = {v: [] for v in PLACEMENTS + ["envelope"]}
    for c in sim.INTERFERED:
        x = ts[f"{c}/x"][:N_TEST]
        burst = ts[f"{c}/burst"][:N_TEST]
        cells = []
        for v in PLACEMENTS:
            per_seed = [auc(gate_score(predict(m, x, dev)["dt"]), burst) for m in models[v]]
            means[v].append(np.mean(per_seed))
            cells.append(f"{np.mean(per_seed):.3f} ({min(per_seed):.3f}-{max(per_seed):.3f})")
        env = auc(envelope_score(x), burst)
        means["envelope"].append(env)
        rows.append([c] + cells + [f"{env:.3f}"])
    rows.append(["mean"] + [f"{np.mean(means[v]):.3f}" for v in PLACEMENTS] + [f"{np.mean(means['envelope']):.3f}"])
    write_text("gate_detection.txt", ["# Sample-level ROC AUC of the learned step size as a burst detector", "",
                                      md_table(["condition"] + PLACEMENTS + ["envelope"], rows)])


if __name__ == "__main__":
    main()
