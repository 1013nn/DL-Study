"""Learned step sizes inside and outside the burst, and where the gate of the input-matrix models closes.

    python -m analysis.step_size      -> results/step_size.txt

Test SNR 12 dB, six interference conditions. Record means: per record, the mean step size inside the nominal burst
and outside it; the mean over records and conditions; reported per seed. Also the sample-level step size of the
learned Mamba-style gate, the Euler and ZOH input gains at initialization, and the gate of the models with an
input-dependent input matrix (inside the burst against outside the burst +-16).
"""
import numpy as np
import torch
import torch.nn.functional as F

import sim
from common import SEEDS3
from common import SEEDS5
from common import device
from common import dilate
from common import load_run
from common import predict
from common import value_range
from common import write_text

GROUPS = [("snr12", v, SEEDS5) for v in ("selective", "rot_sel", "decay_sel", "decoupled")] + [
    ("snr12_dtinit0.01", "selective", SEEDS3), ("snr12_dtlr0.1", "selective", SEEDS3),
    ("snr12_oracle0.01", "selective", SEEDS3), ("snr12_oracle0.01", "decoupled", SEEDS3),
    ("snr12_euler", "selective", SEEDS5), ("snr12_euler", "decoupled", SEEDS5),
    ("snr12_k23_la16", "selective", SEEDS3), ("snr12_k23_la16", "decoupled", SEEDS3),
    ("snr12_m3", "m3_sel", SEEDS3), ("snr12_m3", "m3_dec", SEEDS3), ("snr12_m3", "m3_selA", SEEDS3),
    ("snr12_m3", "m3_decA", SEEDS3), ("snr12_m3", "m3_selS", SEEDS3), ("snr12_m3", "m3_decS", SEEDS3)]
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def masked_mean(values, mask):
    count = mask.sum(1)
    out = np.full(len(values), np.nan)
    ok = count > 0
    out[ok] = (values * mask).sum(1)[ok] / count[ok]
    return out


def record_means(ts, dev):
    say("== record means of the learned step size, inside / outside the nominal burst (per seed)")
    for group in GROUPS:
        inside = []
        outside = []
        for s in group[2]:
            model = load_run(group[0], group[1], s, dev)
            per_in = []
            per_out = []
            for c in sim.INTERFERED:
                dt = predict(model, ts[f"{c}/x"], dev)["dt"]
                burst = ts[f"{c}/burst"]
                per_in.append(np.nanmean(masked_mean(dt, burst)))
                per_out.append(np.nanmean(masked_mean(dt, ~burst)))
            inside.append(np.mean(per_in))
            outside.append(np.mean(per_out))
        inside = np.array(inside)
        outside = np.array(outside)
        say(f"{group[0]:18s} {group[1]:10s} inside {np.round(inside, 3)}  outside {np.round(outside, 3)}  "
            f"inside / outside {value_range(inside / outside)}")


def mamba_samples(ts, dev):
    say("\n== learned Mamba-style gate (runs/snr12), step size at every sample inside the nominal burst")
    for s in SEEDS5:
        model = load_run("snr12", "selective", s, dev)
        values = []
        for c in sim.INTERFERED:
            dt = predict(model, ts[f"{c}/x"], dev)["dt"]
            values.append(dt[ts[f"{c}/burst"]])
        v = np.concatenate(values)
        say(f"seed {s}: mean {v.mean():.3f}, max {v.max():.3f}, min {v.min():.3f}, "
            f"share below 0.5 {100 * (v < 0.5).mean():.3f} %, samples {v.size}")


def euler_gain():
    say("\n== Euler / ZOH input gain at initialization at dt = 0.01 (32 initial modes)")
    omega = 2 * np.pi * np.linspace(10e3, 100e3, 32) / 512e3
    a = -0.005 + 1j * omega
    kappa1 = (np.exp(a) - 1) / a
    kappa001 = (np.exp(a * 0.01) - 1) / a
    g = 0.01 * kappa1 / kappa001
    phase = np.degrees(np.angle(g))
    say(f"|Euler / ZOH| {np.abs(g).min():.3f}-{np.abs(g).max():.3f}; phase {phase.min():.2f}-{phase.max():.2f} degrees")


@torch.no_grad()
def gate_stats(model, x, burst, dev, batch=250):
    """Means inside the burst and outside the burst +-16 of dt, |B_n| / |B|, and |kappa(dt) B_n| / |kappa(1) B|."""
    far = ~dilate(burst, 16)
    sums = {k: [] for k in ("dt_in", "dt_out", "b_in", "b_out", "inj_in", "inj_out")}
    alpha = torch.exp(model.log_alpha)
    a_mat = torch.complex(-alpha, model.omega)
    k1 = ((torch.exp(a_mat) - 1) / a_mat).abs()
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(dev)
        xb = xb / torch.sqrt(torch.mean(xb ** 2, dim=1, keepdim=True) + 1e-12)
        pad_left = model.conv_k - 1 - model.dt_lookahead
        feat = F.silu(model.conv(F.pad(xb[:, None, :], (pad_left, model.dt_lookahead)))).transpose(1, 2)
        dt = F.softplus(model.to_dt(feat)) / model.dt_div
        n_modes = a_mat.shape[0]
        if model.select_b:
            g = model.to_b(feat)
            b_gain = torch.complex(1 + g[..., :n_modes], g[..., n_modes:]).abs()
        else:
            b_gain = torch.ones(dt.shape[0], dt.shape[1], n_modes, device=dev)
        inj = ((torch.exp(a_mat * dt) - 1) / a_mat).abs() / k1 * b_gain
        bb = torch.from_numpy(burst[i:i + batch]).to(dev).float()
        ff = torch.from_numpy(far[i:i + batch]).to(dev).float()
        for item in (("dt", dt.squeeze(-1)), ("b", b_gain.mean(2)), ("inj", inj.mean(2))):
            sums[f"{item[0]}_in"].append(((item[1] * bb).sum(1) / bb.sum(1).clamp(min=1)).cpu().numpy())
            sums[f"{item[0]}_out"].append(((item[1] * ff).sum(1) / ff.sum(1).clamp(min=1)).cpu().numpy())
    return {k: float(np.mean(np.concatenate(sums[k]))) for k in sums}


def input_matrix(ts, dev):
    say("\n== gate of the input-dependent input matrix (per seed, mean over the six interference conditions)")
    for item in (("snr12_selb", "selective"), ("snr12", "selective"), ("snr12_selb", "decoupled"),
                 ("snr12", "decoupled")):
        stats = []
        for s in SEEDS3:
            model = load_run(item[0], item[1], s, dev)
            per = [gate_stats(model, ts[f"{c}/x"], ts[f"{c}/burst"], dev) for c in sim.INTERFERED]
            stats.append({k: float(np.mean([p[k] for p in per])) for k in per[0]})
        cols = []
        for k in ("dt", "b", "inj"):
            ratio = [d[f"{k}_in"] / d[f"{k}_out"] for d in stats]
            cols.append(f"{k} in/out {value_range(ratio)}")
        say(f"{item[0]:10s} {item[1]:10s} " + "; ".join(cols))


def main():
    dev = device()
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    record_means(ts, dev)
    mamba_samples(ts, dev)
    euler_gain()
    input_matrix(ts, dev)
    write_text("step_size.txt", LINES)


if __name__ == "__main__":
    main()
