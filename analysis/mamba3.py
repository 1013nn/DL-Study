"""Mamba-3-inspired variants: step size, angle, and decay inside and outside the burst (no retraining).

    python -m analysis.mamba3      -> results/mamba3.txt

Test SNR 12 dB, six interference conditions, three seeds (runs/snr12_m3; Mamba-style and decoupled from runs/snr12).
Part 1, per seed: mean over samples inside and outside the burst of the step size, the per-sample angle over omega,
and the per-sample decay over alpha (means over the modes). Part 2, per record and then the median over records:
the angle over omega inside the burst, the phase deviation accumulated over the burst (median over the modes), and
the share of the state that survives the burst.
"""
import numpy as np
import torch

import sim
from common import SEEDS3
from common import device
from common import dilate
from common import load_run
from common import value_range
from common import write_text

M3 = ["m3_sel", "m3_dec", "m3_selA", "m3_decA", "m3_selS", "m3_decS"]
COUPLED = ("m3_sel", "m3_selA", "m3_selS")
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def masked(values, mask):
    return float((values * mask).sum() / max(mask.sum(), 1))


@torch.no_grad()
def burst_means(model, ts, dev, batch=250):
    """Part 1 for one model: means inside and outside the burst."""
    omega = model.omega.detach()
    alpha = torch.exp(model.log_alpha.detach())
    acc = {k: [] for k in ("dt_in", "dt_out", "ang_in", "ang_out", "dec_in", "dec_out", "lam_in", "lam_out")}
    for c in sim.INTERFERED:
        x = ts[f"{c}/x"]
        burst = ts[f"{c}/burst"]
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
            bb = burst[i:i + batch]
            model(xb, trace=True)
            values = {
                "dt": model.trace["dt"].cpu().numpy(),
                "ang": (model.trace["angle"] / omega).mean(-1).cpu().numpy(),
                "dec": (model.trace["decay"] / alpha).mean(-1).cpu().numpy(),
                "lam": model.trace["lam"][..., 0].cpu().numpy(),
            }
            for k in values:
                acc[f"{k}_in"].append(masked(values[k], bb))
                acc[f"{k}_out"].append(masked(values[k], ~bb))
    return {k: float(np.mean(acc[k])) for k in acc}


@torch.no_grad()
def burst_records(model, variant, ts, dev, batch=250):
    """Part 2 for one model: per-record angle ratio, phase deviation, surviving state, and step size."""
    omega = model.omega.detach()
    alpha = torch.exp(model.log_alpha).detach()
    acc = {k: [] for k in ("ratio_in", "ratio_out", "dphi", "survive", "dt_in", "dt_out")}
    for c in sim.INTERFERED:
        x = ts[f"{c}/x"]
        burst = ts[f"{c}/burst"]
        far = ~dilate(burst, 16)
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
            bb = torch.from_numpy(burst[i:i + batch]).to(dev)
            ff = torch.from_numpy(far[i:i + batch]).to(dev)
            model(xb, trace=True)
            dt = model.trace["dt"]
            if variant in M3:
                ang = model.trace["angle"]
                dec = model.trace["decay"]
            elif variant == "selective":
                ang = omega * dt[..., None]
                dec = alpha * dt[..., None]
            else:
                ang = omega.expand(dt.shape[0], dt.shape[1], -1)
                dec = alpha.expand_as(ang)
            bi = bb[..., None].float()
            ratio = (ang / omega).mean(2)
            acc["ratio_in"].append(((ratio * bb).sum(1) / bb.sum(1).clamp(min=1)).cpu().numpy())
            acc["ratio_out"].append(((ratio * ff).sum(1) / ff.sum(1).clamp(min=1)).cpu().numpy())
            acc["dphi"].append(((ang - omega) * bi).sum(1).abs().median(1).values.cpu().numpy())
            acc["survive"].append(torch.exp(-(dec * bi).sum(1)).median(1).values.cpu().numpy())
            acc["dt_in"].append(((dt * bb).sum(1) / bb.sum(1).clamp(min=1)).cpu().numpy())
            acc["dt_out"].append(((dt * ff).sum(1) / ff.sum(1).clamp(min=1)).cpu().numpy())
    return {k: float(np.median(np.concatenate(acc[k]))) for k in acc}


def main():
    dev = device()
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    say("== part 1: means inside / outside the burst (per seed)")
    for v in M3:
        stats = [burst_means(load_run("snr12_m3", v, s, dev), ts, dev) for s in SEEDS3]
        dt_ratio = [d["dt_in"] / d["dt_out"] for d in stats]
        dec_ratio = [d["dec_in"] / d["dec_out"] for d in stats]
        if v in COUPLED:
            theta_in = [d["ang_in"] / d["dt_in"] for d in stats]
        else:
            theta_in = [d["ang_in"] for d in stats]
        say(f"{v:8s} dt in/out {value_range(dt_ratio)}; theta/omega inside {value_range(theta_in)}; "
            f"angle/omega inside {value_range([d['ang_in'] for d in stats])}; "
            f"decay in/out {value_range(dec_ratio, 1)}; "
            f"lambda inside {value_range([d['lam_in'] for d in stats])}")
    say("\n== part 2: per record, median over records (per seed)")
    for v in M3 + ["selective", "decoupled"]:
        tag = "snr12_m3" if v in M3 else "snr12"
        stats = [burst_records(load_run(tag, v, s, dev), v, ts, dev) for s in SEEDS3]
        say(f"{v:9s} dt inside {value_range([d['dt_in'] for d in stats])}; angle/omega inside "
            f"{value_range([d['ratio_in'] for d in stats])}, outside {value_range([d['ratio_out'] for d in stats])}; "
            f"phase deviation over the burst {value_range([d['dphi'] for d in stats], 1)} rad; "
            f"surviving state {value_range([d['survive'] for d in stats], 3)}")
    write_text("mamba3.txt", LINES)


if __name__ == "__main__":
    main()
