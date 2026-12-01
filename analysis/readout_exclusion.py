"""Time-averaged power readout with the gated samples left out, on the same state trajectories (no retraining).

    python -m analysis.readout_exclusion     -> results/readout_exclusion.json and .md

Oracle-gate weights (runs/snr12_oracle0.01_out1, three seeds), test SNR 12 dB, six interference conditions. The
head reads either the mean power over all samples, as trained, or the mean over the samples outside the gate.
"""
import numpy as np
import torch

import sim
from common import SEEDS3
from common import device
from common import from_norm
from common import load_args
from common import load_run
from common import md_table
from common import oracle_kwargs
from common import rmse
from common import run_dir
from common import value_range
from common import write_json
from common import write_text

TAG = "snr12_oracle0.01_out1"
PLACEMENTS = ("selective", "rot_sel", "decay_sel", "decoupled")


@torch.no_grad()
def readouts(model, args, x, burst, dev, batch=250):
    """Range from all samples and from the samples outside the gate, the gated share of the power, and the
    gated share of the samples."""
    kw = oracle_kwargs(args, burst)
    out = {"full": [], "excl": [], "share": [], "gated": []}
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
        gate = torch.from_numpy(kw["gate"][i:i + batch]).to(dev)
        model(xb, gate=gate, gate_eps=kw["gate_eps"], gate_out=kw["gate_out"], trace=True)
        h = model.trace["state"]
        power = h.real ** 2 + h.imag ** 2
        keep = (~gate)[..., None].float()
        p_full = torch.log(power.mean(1) + 1e-6)
        p_excl = torch.log((power * keep).sum(1) / keep.sum(1).clamp(min=1) + 1e-6)
        out["full"].append(from_norm(model.head(model.norm(p_full)).squeeze(-1)).float().cpu().numpy())
        out["excl"].append(from_norm(model.head(model.norm(p_excl)).squeeze(-1)).float().cpu().numpy())
        share = (power * (1 - keep)).sum(1) / power.sum(1).clamp(min=1e-12)
        out["share"].append(share.mean(1).float().cpu().numpy())
        out["gated"].append(gate.float().mean(1).cpu().numpy())
    return {k: np.concatenate(out[k]) for k in out}


def main():
    dev = device()
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    result = {}
    rows = []
    geo = {}
    for v in PLACEMENTS:
        per = {"full": [], "excl": [], "share": [], "gated": []}
        for s in SEEDS3:
            model = load_run(TAG, v, s, dev)
            args = load_args(run_dir(TAG, v, s) + "/ckpt.pt")
            seed_vals = {"full": [], "excl": [], "share": [], "gated": []}
            for c in sim.INTERFERED:
                r = readouts(model, args, ts[f"{c}/x"], ts[f"{c}/burst"], dev)
                R = ts[f"{c}/R"]
                seed_vals["full"].append(rmse(r["full"] - R))
                seed_vals["excl"].append(rmse(r["excl"] - R))
                seed_vals["share"].append(float(np.mean(r["share"])))
                seed_vals["gated"].append(float(np.mean(r["gated"])))
            for k in per:
                per[k].append(seed_vals[k])
            print(f"{v} seed {s} done", flush=True)
        result[v] = per
        full = np.exp(np.log(np.array(per["full"])).mean(1))
        excl = np.exp(np.log(np.array(per["excl"])).mean(1))
        geo[v] = {"full": full, "excl": excl}
        rows.append([v, value_range(full), value_range(excl), value_range(excl / full),
                     f"{100 * np.mean(per['share']):.0f}%", f"{100 * np.mean(per['gated']):.0f}%"])
    gaps = []
    for pair in (("decay_sel", "decoupled"), ("selective", "rot_sel")):
        full = geo[pair[0]]["full"] / geo[pair[1]]["full"]
        excl = geo[pair[0]]["excl"] / geo[pair[1]]["excl"]
        gaps.append([f"{pair[0]} / {pair[1]}", value_range(full), value_range(excl), value_range(excl / full)])
    write_json("readout_exclusion.json", result)
    md = ["# Readout with the gated samples left out (oracle-gate weights, test SNR 12 dB, three seeds)", "",
          "Per seed, the geometric mean of the RMSE (m) over the six interference conditions; ranges over seeds.", "",
          md_table(["placement", "all samples", "outside the gate", "outside / all", "gated share of the power",
                    "gated share of the samples"], rows), "",
          md_table(["ratio", "all samples", "outside the gate", "change"], gaps)]
    write_text("readout_exclusion.md", md)


if __name__ == "__main__":
    main()
