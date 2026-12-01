"""The same test records with and without the interferer (no retraining).

    python -m analysis.paired_eval      -> results/paired_eval.txt

Every interfered test record also exists without the interferer (same target and noise). The difference between
the two RMSEs separates the ordinary readout error from the error the interferer adds. Test SNR 12 dB.
"""
import numpy as np

import sim
from common import SEEDS3
from common import SEEDS5
from common import device
from common import load_run
from common import md_table
from common import mean_sd
from common import predict
from common import rmse
from common import write_text

GROUPS = [("snr12", ("selective", "decoupled", "decay_sel", "rot_sel", "lti"), SEEDS5),
          ("snr12_dtlr0.1", ("selective",), SEEDS3), ("snr12_dtinit0.01", ("selective",), SEEDS3)]


def main():
    dev = device()
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    lines = ["# Paired evaluation: the same records with and without the interferer (test SNR 12 dB)", "",
             "RMSE (m) over the six interference conditions pooled; mean and SD over seeds. Added error = "
             "sqrt(interfered^2 - removed^2).", ""]
    for group in GROUPS:
        rows = []
        for v in group[1]:
            clean_cond = []
            removed = []
            interfered = []
            for s in group[2]:
                model = load_run(group[0], v, s, dev)
                err_removed = []
                err_interfered = []
                for c in sim.INTERFERED:
                    R = ts[f"{c}/R"]
                    err_removed.append(predict(model, ts[f"{c}/x_clean"], dev)["pred"] - R)
                    err_interfered.append(predict(model, ts[f"{c}/x"], dev)["pred"] - R)
                clean_cond.append(rmse(predict(model, ts["clean/x"], dev)["pred"] - ts["clean/R"]))
                removed.append(rmse(np.concatenate(err_removed)))
                interfered.append(rmse(np.concatenate(err_interfered)))
            removed = np.array(removed)
            interfered = np.array(interfered)
            added = np.sqrt(np.maximum(interfered ** 2 - removed ** 2, 0))
            rows.append([v, len(group[2]), mean_sd(clean_cond), mean_sd(removed), mean_sd(interfered),
                         mean_sd(added), mean_sd(interfered / removed, 1)])
        lines += [f"## {group[0]}", "",
                  md_table(["variant", "seeds", "condition without interference", "interference removed",
                            "interfered", "added error", "interfered / removed"], rows), ""]
    write_text("paired_eval.txt", lines)


if __name__ == "__main__":
    main()
