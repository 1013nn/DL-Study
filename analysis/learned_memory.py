"""Learned memory of the modes: per seed, the median over the 32 modes of 1/alpha_k (initial value 200 samples).

    python -m analysis.learned_memory      -> results/learned_memory.txt
"""
import numpy as np
import torch

from common import SEEDS3
from common import SEEDS5
from common import load_run
from common import md_table
from common import value_range
from common import write_text

GROUPS = [("snr12_oracle0.01_out1", SEEDS3, "oracle gate, time-averaged power"),
          ("snr12", SEEDS5, "learned gate, time-averaged power"),
          ("snr12_oracle0.01_out1_last", SEEDS3, "oracle gate, final state"),
          ("snr12_last", SEEDS3, "learned gate, final state")]
PLACEMENTS = ("selective", "rot_sel", "decay_sel", "decoupled")


def medians(tag, variant, seeds):
    out = []
    for s in seeds:
        model = load_run(tag, variant, s, torch.device("cpu"))
        out.append(float(np.median(1 / torch.exp(model.log_alpha).detach().numpy())))
    return np.array(out)


def main():
    rows = []
    for group in GROUPS:
        for v in PLACEMENTS:
            m = medians(group[0], v, group[1])
            rows.append([group[2], v, f"{m.mean():.1f}", value_range(m, 1)])
    write_text("learned_memory.txt", ["# Median over the modes of 1/alpha_k (samples)", "",
                                      md_table(["runs", "placement", "mean over seeds", "range over seeds"], rows)])


if __name__ == "__main__":
    main()
