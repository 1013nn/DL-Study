"""One readout, several gates: oracle-gate weights fed the true mask, a tuned envelope mask, or the binarized
learned gate of the decoupled placement (no retraining).

    python -m analysis.detector_swap      -> results/detector_swap.txt

Test SNR 12 dB, three seeds. Masks: the true burst +-16 (as in training); the tuned envelope detector with a guard
of 8 or 16 samples; the learned step size of the decoupled placement of the same seed (runs/snr12), blanked where
its moving mean over 33 samples is below half of its 95th percentile, guard 16. Each mask is also used for LS.
"""
import numpy as np

import sim
from classic import TUNED_DETECTOR
from classic import envelope_keep
from classic import gate_keep
from classic import ls_range
from common import SEEDS3
from common import device
from common import dilate
from common import load_run
from common import md_table
from common import predict
from common import rmse
from common import value_range
from common import write_text

ORACLE_TAG = "snr12_oracle0.01_out1"
READERS = ["selective", "rot_sel", "decay_sel", "decoupled"]
GATES = ["true", "envelope guard 8", "envelope guard 16", "learned"]


def masks_for(ts, dev):
    """Gate masks (True = gated) per (seed, condition, gate)."""
    tuned16 = dict(TUNED_DETECTOR)
    tuned16["guard"] = 16
    out = {}
    for s in SEEDS3:
        model = load_run("snr12", "decoupled", s, dev)
        for c in sim.COND_NAMES:
            x = ts[f"{c}/x"]
            dt = predict(model, x, dev)["dt"]
            out[(s, c, "true")] = dilate(ts[f"{c}/burst"], 16)
            out[(s, c, "envelope guard 8")] = ~envelope_keep(x, **TUNED_DETECTOR)
            out[(s, c, "envelope guard 16")] = ~envelope_keep(x, **tuned16)
            out[(s, c, "learned")] = ~gate_keep(dt, smooth=33, thr=0.5, guard=16)
    return out


def main():
    dev = device()
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    masks = masks_for(ts, dev)
    lines = ["# One readout, several gates (test SNR 12 dB, three seeds)", "",
             "## mask quality and LS on the kept samples"]
    quality = []
    ls_rows = []
    for g in GATES:
        miss = []
        false = []
        ls = []
        for c in sim.COND_NAMES:
            burst = ts[f"{c}/burst"]
            ring = dilate(burst, 16)
            per = [masks[(s, c, g)] for s in SEEDS3]
            if c != "clean":
                miss.append(np.mean([(burst & ~m).sum() / max(burst.sum(), 1) for m in per]))
            false.append(np.mean([(m & ~ring).sum() / max((~ring).sum(), 1) for m in per]))
            ls.append(np.mean([rmse(ls_range(ts[f"{c}/x"], ~m) - ts[f"{c}/R"]) for m in per]))
        quality.append([g, f"{100 * np.mean(miss):.2f} %", f"{100 * np.mean(false):.2f} %"])
        ls_rows.append([g] + [f"{v:.2f}" for v in ls])
    lines += [md_table(["gate", "missed burst samples", "gated outside the burst +-16"], quality), "",
              md_table(["gate"] + sim.COND_NAMES, ls_rows), ""]
    for reader in READERS:
        rows = []
        for g in GATES:
            per_cond = {c: [] for c in sim.COND_NAMES}
            for s in SEEDS3:
                model = load_run(ORACLE_TAG, reader, s, dev)
                for c in sim.COND_NAMES:
                    pred = predict(model, ts[f"{c}/x"], dev, gate=masks[(s, c, g)], gate_eps=0.01, gate_out=1.0)["pred"]
                    per_cond[c].append(rmse(pred - ts[f"{c}/R"]))
            per_seed = np.exp(np.mean(np.log(np.array([per_cond[c] for c in sim.COND_NAMES])), 0))
            rows.append([g] + [f"{np.mean(per_cond[c]):.2f}" for c in sim.COND_NAMES] + [value_range(per_seed)])
        lines += [f"## reader: {reader} trained with the oracle gate (RMSE, m, mean over seeds)", "",
                  md_table(["gate"] + sim.COND_NAMES + ["geometric mean over conditions, per seed"], rows), ""]
    write_text("detector_swap.txt", lines)


if __name__ == "__main__":
    main()
