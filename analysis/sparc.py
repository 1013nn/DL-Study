"""SPARC-inspired variants: RMSE ratios and the behavior of the shared controls (no retraining).

    python -m analysis.sparc      -> results/sparc.txt

Ratios after training at 12 dB (runs/snr12_sparc against runs/snr12) at test SNRs 12, 6, and 18 dB, and after
mixed-SNR training (runs/snrmix0-21_n10000) at test SNRs 0 to 21 dB. Diagnostics at a test SNR of 12 dB on the
first 500 records of each interference condition: write gain inside / outside the burst (mean over modes; for the
step-size placements |kappa(dt)| / |kappa(1)|), phase change |phase - omega| / omega, the phase deviation
accumulated over the burst, the decay multiplier, and the controls c and d. Learned parameters: median 1/alpha_k
and the number of modes whose write gate closes when c falls (eta_k > 0).
"""
import numpy as np
import torch

import sim
from common import SEEDS3
from common import device
from common import load_run
from common import ratio_text
from common import run_rmse
from common import seed_log_ratio
from common import write_text

VARIANTS = ["sparc", "sparc_nc", "sparc_ro", "sparc_st", "decoupled", "selective"]
SPARC = ("sparc", "sparc_nc", "sparc_ro", "sparc_st")
PAIRS = [("sparc", "decoupled"), ("sparc_nc", "decoupled"), ("sparc_ro", "decoupled"), ("sparc_st", "decoupled"),
         ("selective", "sparc"), ("selective", "sparc_nc"), ("sparc_nc", "sparc"), ("sparc", "sparc_ro"),
         ("sparc_ro", "sparc_st"), ("sparc", "sparc_st"), ("sparc_nc", "sparc_st"), ("selective", "decoupled")]
MIXED = "snrmix0-21_n10000"
N_DIAG = 500
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def tags(mixed):
    if mixed:
        return {v: MIXED for v in VARIANTS}
    return {v: ("snr12_sparc" if v in SPARC else "snr12") for v in VARIANTS}


def ratios(mixed):
    tag = tags(mixed)
    snrs = [str(x) for x in range(0, 22, 3)] if mixed else ["12", "6", "18"]
    say(f"== RMSE ratios, {'mixed-SNR training' if mixed else 'training at 12 dB'}")
    for snr in snrs:
        for pair in PAIRS:
            a = run_rmse(tag[pair[0]], pair[0], SEEDS3, snr)
            b = run_rmse(tag[pair[1]], pair[1], SEEDS3, snr)
            say(f"SNR{snr} {pair[0]}/{pair[1]}: {ratio_text(seed_log_ratio(a, b))}; "
                f"{pair[0]}<{pair[1]} in {(a < b).sum()}/{a.size}")


def masked(values, mask):
    return float((values * mask).sum() / max(mask.sum(), 1))


@torch.no_grad()
def diagnostics(model, variant, ts, dev, batch=250):
    alpha = torch.exp(model.log_alpha.detach())
    omega = model.omega.detach()
    a_mat = torch.complex(-alpha, omega)
    k1 = ((torch.exp(a_mat) - 1) / a_mat).abs()
    keys = ("w_in", "w_out", "ph_in", "ph_out", "dec_in", "dec_out", "c_in", "c_out", "d_in", "d_out", "cum")
    acc = {k: [] for k in keys}
    for c in sim.INTERFERED:
        x = ts[f"{c}/x"][:N_DIAG]
        burst = ts[f"{c}/burst"][:N_DIAG]
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
            bb = burst[i:i + batch]
            model(xb, trace=True)
            dt = model.trace["dt"]
            if variant in SPARC:
                write = model.trace["write"].mean(-1)
                dphase = model.trace["dphase"]
                decay = (model.trace["decay"] / alpha).mean(-1)
                if variant == "sparc_st":
                    decay = torch.ones_like(decay)
                cc = model.trace["c"][..., 0]
                dd = model.trace["d"][..., 0]
            else:
                dtc = dt[..., None]
                write = ((torch.exp(a_mat * dtc) - 1) / a_mat).abs().div(k1).mean(-1)
                if variant == "selective":
                    dphase = (dtc - 1) * omega
                    decay = dt
                else:
                    dphase = torch.zeros(dt.shape + (len(omega),), device=dt.device)
                    decay = torch.ones_like(dt)
                cc = torch.zeros_like(dt)
                dd = torch.zeros_like(dt)
            bt = torch.from_numpy(bb).to(dev)
            cum = (dphase * bt[..., None]).sum(1).abs().mean(-1)
            acc["cum"].append(float(cum[bt.any(1)].mean()))
            rel = (dphase.abs() / omega).mean(-1)
            values = {"w": write, "ph": rel, "dec": decay, "c": cc, "d": dd}
            for k in values:
                arr = values[k].cpu().numpy()
                acc[f"{k}_in"].append(masked(arr, bb))
                acc[f"{k}_out"].append(masked(arr, ~bb))
    return {k: float(np.mean(acc[k])) for k in acc}


def diagnostics_report(mixed, dev):
    tag = tags(mixed)
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    say(f"\n== diagnostics, {'mixed-SNR training' if mixed else 'training at 12 dB'} (per seed)")
    say("variant   seed      write in  out   in/out  phase/omega in  out    cum (rad)  decay in  out   c in / out  "
        "d in / out")
    for v in VARIANTS:
        for s in SEEDS3:
            r = diagnostics(load_run(tag[v], v, s, dev), v, ts, dev)
            say(f"{v:9s} {s}  {r['w_in']:.3f}  {r['w_out']:.3f}  {r['w_in'] / r['w_out']:.3f}  {r['ph_in']:.4f}  "
                f"{r['ph_out']:.4f}  {r['cum']:.2f}  {r['dec_in']:.3f}  {r['dec_out']:.3f}  "
                f"{r['c_in']:+.2f} / {r['c_out']:+.2f}  {r['d_in']:+.3f} / {r['d_out']:+.3f}")


def parameters(mixed):
    tag = tags(mixed)
    say(f"\n== learned parameters, {'mixed-SNR training' if mixed else 'training at 12 dB'}")
    for v in VARIANTS[:5]:
        for s in SEEDS3:
            model = load_run(tag[v], v, s, torch.device("cpu"))
            memory = 1 / torch.exp(model.log_alpha).detach().numpy()
            line = f"{v:9s} {s}  median 1/alpha {np.median(memory):6.1f}"
            if v in SPARC:
                eta = model.w_v.detach().numpy()
                line += f"  eta > 0 in {(eta > 0).sum()}/{len(eta)} modes"
            say(line)


def main():
    dev = device()
    for mixed in (False, True):
        ratios(mixed)
        diagnostics_report(mixed, dev)
        parameters(mixed)
        say()
    write_text("sparc.txt", LINES)


if __name__ == "__main__":
    main()
