"""Does the training loss favor closing the gate? Checkpoints saved during training (no retraining).

    python -m analysis.gate_direction      -> results/gate_direction.json and .txt

On 2000 interfered records from the training distribution, the step size inside the burst (+-16 samples) is
multiplied by s, and the training loss L(s) is compared with L(1). The local slope d log L / d log s at s = 1 comes
from the gradient. Checkpoints: runs/snr12_traj (epochs 0 to 30) and the final weights of runs/snr12.
"""
import glob
import os
import re

import numpy as np
import torch

import sim
from common import R_HALF
from common import device
from common import dilate
from common import load_model
from common import to_norm
from common import write_json
from common import write_text

PLACEMENTS = ["decoupled", "decay_sel", "rot_sel", "selective"]
DATA_SEED = 8_200_000
SCALES = (0.99, 0.95, 0.9, 0.8, 0.5)
GUARD = 16


def measure(model, X, Y, masks, dev, batch=250):
    """Loss, slopes for each mask, L(s)/L for the first mask, and the step size inside and outside it."""
    for p in model.parameters():
        p.requires_grad_(False)
    main = list(masks)[0]
    n = len(X)
    sse = 0.0
    grad = {k: 0.0 for k in masks}
    sse_scaled = {s: 0.0 for s in SCALES}
    dt_in = []
    dt_out = []
    for i in range(0, n, batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(dev)
        yb = torch.from_numpy(Y[i:i + batch]).to(dev)
        mul = torch.ones(xb.shape, device=dev, requires_grad=True)
        y = model(xb, dt_mul=mul, trace=True)
        err = ((y - yb) ** 2).sum()
        err.backward()
        g = mul.grad.detach()
        for k in masks:
            grad[k] += float((g * torch.from_numpy(masks[k][i:i + batch]).to(dev)).sum())
        sse += float(err.detach())
        dt = model.trace["dt"].cpu().numpy()
        m = masks[main][i:i + batch]
        dt_in.append(dt[m])
        dt_out.append(dt[~m])
        mb = torch.from_numpy(masks[main][i:i + batch]).to(dev).float()
        with torch.no_grad():
            for s in SCALES:
                y2 = model(xb, dt_mul=1 + (s - 1) * mb)
                sse_scaled[s] += float(((y2 - yb) ** 2).sum())
    loss = sse / n
    dt_in = np.concatenate(dt_in)
    dt_out = np.concatenate(dt_out)
    return {"loss": loss, "rmse_m": float(np.sqrt(loss) * R_HALF),
            "slope": {k: (grad[k] / n) / loss for k in masks},
            "ratio": {f"{s:g}": (sse_scaled[s] / n) / loss for s in SCALES},
            "dt_in_mean": float(dt_in.mean()), "dt_out_mean": float(dt_out.mean())}


def checkpoints():
    """(variant, seed, epoch label, path) of the trajectory checkpoints and the final weights."""
    out = []
    for path in sorted(glob.glob(os.path.join("runs", "snr12_traj", "*_s*", "ckpt_ep*.pt"))):
        name = os.path.basename(os.path.dirname(path)).rsplit("_s", 1)
        epoch = int(re.search(r"ckpt_ep(\d+)\.pt$", path).group(1))
        out.append({"variant": name[0], "seed": int(name[1]), "epoch": str(epoch), "path": path})
    for path in sorted(glob.glob(os.path.join("runs", "snr12", "*_s*", "ckpt.pt"))):
        name = os.path.basename(os.path.dirname(path)).rsplit("_s", 1)
        if name[0] in PLACEMENTS:
            out.append({"variant": name[0], "seed": int(name[1]), "epoch": "final", "path": path})
    return out


def summary_lines(res):
    lines = ["== gate direction on the training loss (epochs 1 to 10: 15 checkpoints per placement)"]
    for v in PLACEMENTS:
        early = [res[v][e][s] for e in res[v] if e.isdigit() and 1 <= int(e) <= 10 for s in res[v][e]]
        slopes = [r["slope"]["burst+guard"] for r in early]
        parts = [f"slope > 0 at {sum(x > 0 for x in slopes)}/{len(slopes)}"]
        for s in SCALES:
            raised = sum(r["ratio"][f"{s:g}"] > 1 for r in early)
            parts.append(f"L({s:g}) > L at {raised}/{len(early)}")
        lines.append(f"{v:10s} " + "; ".join(parts))
        for e in ("0", "30"):
            vals = [res[v][e][s]["ratio"]["0.5"] for s in res[v].get(e, {})]
            dts = [res[v][e][s]["dt_in_mean"] for s in res[v].get(e, {})]
            lines.append(f"           epoch {e}: L(0.5)/L {np.round(vals, 2)}, in-burst dt {np.round(dts, 3)}")
    return lines


def main():
    dev = device()
    d = sim.generate(np.random.default_rng(DATA_SEED), 2000, 12.0, p_interf=1.0)
    X = d["x"]
    Y = to_norm(d["R"]).astype(np.float32)
    masks = {"burst+guard": dilate(d["burst"], GUARD), "burst": d["burst"]}
    res = {}
    for job in checkpoints():
        r = measure(load_model(job["path"], dev), X, Y, masks, dev)
        res.setdefault(job["variant"], {}).setdefault(job["epoch"], {})[str(job["seed"])] = r
        print(f"{job['variant']:10s} seed {job['seed']} epoch {job['epoch']:>5}: slope "
              f"{r['slope']['burst+guard']:+.3f}  L(0.5)/L {r['ratio']['0.5']:.3f}", flush=True)
    write_json("gate_direction.json", res)
    write_text("gate_direction.txt", summary_lines(res))


if __name__ == "__main__":
    main()
