"""Shared helpers: seeds, range normalization, loading and running trained models, statistics, and tables."""
import json
import math
import os

import numpy as np
import torch

from baselines import BASELINES
from baselines import make_baseline
from classic import dilate
from model import SSMRanger

RUNS = "runs"
DATA = "data"
RESULTS = "results"
SEEDS5 = [20261112, 20261113, 20261114, 20261115, 20261116]
SEEDS3 = SEEDS5[:3]
R_MID = 550.0
R_HALF = 450.0
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def to_norm(R):
    return (R - R_MID) / R_HALF


def from_norm(y):
    return y * R_HALF + R_MID


def rmse(error):
    return float(np.sqrt(np.mean(np.asarray(error, np.float64) ** 2)))


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_dir(tag, variant, seed):
    return os.path.join(RUNS, tag, f"{variant}_s{seed}")


def load_args(path):
    return torch.load(path, map_location="cpu", weights_only=False)["args"]


def build_model(args):
    """Untrained model with the settings of a run (args as saved by train.py)."""
    if args["variant"] in BASELINES:
        return make_baseline(args["variant"])
    return SSMRanger(args["variant"], select_b=args.get("select_b", False), chunk=args.get("chunk", 32),
                     dt_init=args.get("dt_init", 1.0), readout=args.get("readout", "power"),
                     conv_k=args.get("dt_kernel", 7), dt_lookahead=args.get("dt_lookahead", 0),
                     inject=args.get("inject", "zoh"))


def load_model(path, dev):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["args"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev).eval()


def load_run(tag, variant, seed, dev):
    return load_model(os.path.join(run_dir(tag, variant, seed), "ckpt.pt"), dev)


def oracle_kwargs(args, burst):
    """Forward arguments that reproduce the oracle gate a run was trained with (empty for learned gates)."""
    eps = args.get("oracle_gate") or None
    if not eps:
        return {}
    return {"gate": dilate(burst, args.get("oracle_guard") or 16), "gate_eps": eps,
            "gate_out": args.get("oracle_out") or None}


@torch.no_grad()
def predict(model, x, dev, batch=250, gate=None, decay_fill=None, **kwargs):
    """Range estimates (m) and step sizes of a model on records x; gate and decay_fill are boolean masks."""
    model.eval()
    preds = []
    dts = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
        gb = None
        if gate is not None:
            gb = torch.from_numpy(gate[i:i + batch]).to(dev)
        fb = None
        if decay_fill is not None:
            fb = torch.from_numpy(decay_fill[i:i + batch]).to(dev)
        y = model(xb, gate=gb, decay_fill=fb, trace=True, **kwargs)
        preds.append(from_norm(y).float().cpu().numpy())
        dts.append(model.trace["dt"].float().cpu().numpy())
    return {"pred": np.concatenate(preds), "dt": np.concatenate(dts)}


def run_rmse(tag, variant, seeds, snr="12", conds=None):
    """Test RMSE [seed, condition] from runs/<tag>/<variant>_s<seed>/summary.json."""
    from sim import COND_NAMES
    names = conds or COND_NAMES
    out = []
    for s in seeds:
        with open(os.path.join(run_dir(tag, variant, s), "summary.json"), encoding="utf-8") as f:
            r = json.load(f)["rmse"][snr]
        out.append([r[c] for c in names])
    return np.array(out)


def summary(tag, variant, seed):
    with open(os.path.join(run_dir(tag, variant, seed), "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def interval(log_ratios):
    """Geometric mean over seeds of the per-seed ratios and its nominal 95 % t interval."""
    lg = np.asarray(log_ratios, float)
    m = lg.mean()
    h = T_975[len(lg) - 1] * lg.std(ddof=1) / math.sqrt(len(lg))
    return {"geo": math.exp(m), "lo": math.exp(m - h), "hi": math.exp(m + h)}


def ratio_text(log_ratios, d=2):
    """'a-b per seed; geo g [lo, hi] (n=n)' from per-seed log ratios."""
    lg = np.asarray(log_ratios, float)
    span = f"{np.exp(lg.min()):.{d}f}-{np.exp(lg.max()):.{d}f}"
    if len(lg) < 2:
        return f"{span} (n=1)"
    iv = interval(lg)
    return f"{span} per seed; geo {iv['geo']:.{d}f} [{iv['lo']:.{d}f}, {iv['hi']:.{d}f}] (n={len(lg)})"


def seed_log_ratio(a, b):
    """Per-seed mean over conditions of log(a / b) for arrays [seed, condition]."""
    return np.log(a / b).mean(1)


def value_range(v, d=2):
    v = np.asarray(v, float)
    return f"{v.min():.{d}f}-{v.max():.{d}f}"


def mean_sd(v, d=2):
    v = np.asarray(v, float)
    if len(v) == 1:
        return f"{v.mean():.{d}f}"
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def write_text(name, lines):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def write_json(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print(f"wrote {path}")
