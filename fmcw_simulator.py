import argparse
import csv
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch

from model import BASELINES
from model import SSMRanger
from model import VARIANTS
from model import make_baseline
from model import n_params

C0 = 3e8
VAL_SEED = 5_550_555
TAPER_START = 300e3
TAPER_STOP = 450e3


@dataclass(frozen=True)
class Config:
    fc: float = 4e9
    bandwidth: float = 15e6
    T: float = 1e-3
    fs_sim: float = 1.024e6
    dec: int = 2
    f_cut: float = 120e3
    ntaps: int = 129
    r_min: float = 100.0
    r_max: float = 1000.0
    amp_lo: float = 0.7
    amp_hi: float = 1.3

    @property
    def slope(self):
        return self.bandwidth / self.T

    @property
    def fs(self):
        return self.fs_sim / self.dec

    @property
    def n_sim(self):
        return int(round(self.T * self.fs_sim))

    @property
    def N(self):
        return self.n_sim // self.dec

    def range_to_freq(self, r):
        return 2.0 * self.slope * np.asarray(r) / C0

    def freq_to_range(self, f):
        return np.asarray(f) * C0 / (2.0 * self.slope)


CFG = Config()
CONDITIONS = [
    {"name": "clean", "sir": None, "duty": None},
    {"name": "sir0_d0.2", "sir": 0.0, "duty": 0.2},
    {"name": "sir0_d0.5", "sir": 0.0, "duty": 0.5},
    {"name": "sir-10_d0.2", "sir": -10.0, "duty": 0.2},
    {"name": "sir-10_d0.5", "sir": -10.0, "duty": 0.5},
    {"name": "sir-20_d0.2", "sir": -20.0, "duty": 0.2},
    {"name": "sir-20_d0.5", "sir": -20.0, "duty": 0.5},
]
COND_NAMES = [c["name"] for c in CONDITIONS]
INTERFERED = COND_NAMES[1:]


def lpf_taps(cfg=CFG):
    n = np.arange(cfg.ntaps) - (cfg.ntaps - 1) / 2
    wc = 2 * cfg.f_cut / cfg.fs_sim
    h = wc * np.sinc(wc * n) * np.hamming(cfg.ntaps)
    return h / h.sum()


LPF = lpf_taps()


def lpf_decimate(x, cfg=CFG, h=LPF):
    n = x.shape[-1]
    length = n + len(h) - 1
    nfft = 1 << (length - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)
    delay = (len(h) - 1) // 2
    return y[..., delay:delay + n][..., ::cfg.dec]


def interference_taper(f_inst):
    ramp = np.cos(0.5 * np.pi * (f_inst - TAPER_START) / (TAPER_STOP - TAPER_START)) ** 2
    return np.where(f_inst <= TAPER_START, 1.0, np.where(f_inst >= TAPER_STOP, 0.0, ramp))


def generate(rng, n, snr_db, sir_db=None, duty=None, p_interf=1.0,
             sir_range=(-20.0, 0.0), duty_range=(0.1, 0.5), cfg=CFG):
    t = np.arange(cfg.n_sim) / cfg.fs_sim
    R = rng.uniform(cfg.r_min, cfg.r_max, n)
    fb = cfg.range_to_freq(R)
    amp = rng.uniform(cfg.amp_lo, cfg.amp_hi, n)
    phase = rng.uniform(0, 2 * np.pi, n)
    s_sim = amp[:, None] * np.cos(2 * np.pi * fb[:, None] * t[None, :] + phase[:, None])
    w_sim = rng.standard_normal((n, cfg.n_sim))

    has = rng.random(n) < p_interf
    if sir_db is None:
        sir = rng.uniform(sir_range[0], sir_range[1], n)
    else:
        sir = np.full(n, float(sir_db))
    if duty is None:
        dut = rng.uniform(duty_range[0], duty_range[1], n)
    else:
        dut = np.full(n, float(duty))
    Tb = dut * cfg.T
    mu = 2 * cfg.f_cut / Tb * rng.choice([-1.0, 1.0], n)
    tc = rng.uniform(Tb / 2, cfg.T - Tb / 2)
    phi = rng.uniform(0, 2 * np.pi, n)
    tau = t[None, :] - tc[:, None]
    taper = interference_taper(np.abs(mu[:, None] * tau))
    i_sim = taper * np.cos(np.pi * mu[:, None] * tau ** 2 + phi[:, None])

    s = lpf_decimate(s_sim, cfg)
    w = lpf_decimate(w_sim, cfg)
    i = lpf_decimate(i_sim, cfg)

    p_signal = np.mean(s ** 2, axis=1)
    p_noise_unit = np.sum(LPF ** 2)
    sigma = np.sqrt(p_signal / (10 ** (snr_db / 10) * p_noise_unit))
    w = w * sigma[:, None]
    p_interf_raw = np.mean(i ** 2, axis=1) + 1e-30
    gain = np.sqrt(p_signal / (10 ** (sir / 10) * p_interf_raw)) * has
    i = i * gain[:, None]

    tn = np.arange(cfg.N) / cfg.fs
    burst = (np.abs(tn[None, :] - tc[:, None]) <= Tb[:, None] / 2) & has[:, None]

    return {
        "x": (s + w + i).astype(np.float32),
        "x_clean": (s + w).astype(np.float32),
        "R": R.astype(np.float32),
        "burst": burst,
        "has_interf": has,
        "sir": sir.astype(np.float32),
        "duty": dut.astype(np.float32),
    }


def test_seed(snr_db, cond_index):
    return 7_000_000 + int(round(snr_db * 10)) * 100 + cond_index


def testset_path(data_dir, snr_db, n):
    return os.path.join(data_dir, f"test_snr{snr_db:g}_n{n}.npz")


def load_or_make_testset(data_dir, snr_db, n=2000):
    os.makedirs(data_dir, exist_ok=True)
    path = testset_path(data_dir, snr_db, n)
    if os.path.exists(path):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    out = {}
    for index in range(len(CONDITIONS)):
        cond = CONDITIONS[index]
        rng = np.random.default_rng(test_seed(snr_db, index))
        if cond["sir"] is None:
            d = generate(rng, n, snr_db, p_interf=0.0)
        else:
            d = generate(rng, n, snr_db, sir_db=cond["sir"], duty=cond["duty"], p_interf=1.0)
        for key in ("x", "x_clean", "R", "burst"):
            out[f"{cond['name']}/{key}"] = d[key]
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, **out)
    try:
        os.replace(tmp, path)
    except OSError:
        os.remove(tmp)
    return out


F_LO = 500.0
F_HI = 120e3
DEFAULT_DETECTOR = {"window": 51, "factor": 2.0, "q": 25, "guard": 16}
TUNED_DETECTOR = {"window": 17, "factor": 2.0, "q": 10, "guard": 8}
ORACLE_GUARD = 16


def blackman_harris(n):
    k = np.arange(n) * 2 * np.pi / n
    return 0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)


def fft_peak(x, nfft, window, interp):
    spec = np.abs(np.fft.rfft(x * window, nfft, axis=1))
    f = np.arange(spec.shape[1]) * CFG.fs / nfft
    spec[:, (f < F_LO) | (f > F_HI)] = 0
    k = np.argmax(spec, axis=1)
    if not interp:
        return f[k]
    rows = np.arange(len(x))
    k_lo = np.clip(k - 1, 0, spec.shape[1] - 1)
    k_hi = np.clip(k + 1, 0, spec.shape[1] - 1)
    left = np.log(spec[rows, k_lo] + 1e-12)
    mid = np.log(spec[rows, k] + 1e-12)
    right = np.log(spec[rows, k_hi] + 1e-12)
    den = left - 2 * mid + right
    delta = np.where(np.abs(den) > 1e-12, 0.5 * (left - right) / den, 0.0)
    return (k + np.clip(delta, -0.5, 0.5)) * CFG.fs / nfft


def ls_cost(x, w, f, t):
    ph = 2 * np.pi * f[:, :, None] * t[None, None, :]
    c = np.cos(ph)
    s = np.sin(ph)
    wx = (w * x)[:, None, :]
    wb = w[:, None, :]
    cc = (wb * c * c).sum(-1)
    ss = (wb * s * s).sum(-1)
    cs = (wb * c * s).sum(-1)
    xc = (wx * c).sum(-1)
    xs = (wx * s).sum(-1)
    det = cc * ss - cs ** 2 + 1e-12
    a = (ss * xc - cs * xs) / det
    b = (cc * xs - cs * xc) / det
    return (w * x * x).sum(-1)[:, None] - (a * xc + b * xs)


def ls_estimate(x, w, chunk=100, grid=41, rounds=5):
    t = np.arange(x.shape[1]) / CFG.fs
    nfft = 8192
    f0 = fft_peak(x * w, nfft, np.ones(x.shape[1]), interp=False)
    out = np.empty(len(x))
    for i in range(0, len(x), chunk):
        xi = x[i:i + chunk].astype(np.float64)
        wi = w[i:i + chunk].astype(np.float64)
        fi = f0[i:i + chunk]
        half = 1.5 * CFG.fs / nfft
        for _ in range(rounds):
            cand = fi[:, None] + np.linspace(-half, half, grid)[None, :]
            cost = ls_cost(xi, wi, cand, t)
            fi = cand[np.arange(len(xi)), np.argmin(cost, axis=1)]
            half = 2 * (2 * half / (grid - 1))
        out[i:i + chunk] = fi
    return out


def ls_range(x, keep):
    return CFG.freq_to_range(ls_estimate(x, keep.astype(np.float64)))


def moving_average(v, w):
    p = w // 2
    c = np.cumsum(np.pad(v.astype(np.float64), ((0, 0), (p + 1, w - 1 - p))), axis=1)
    return (c[:, w:] - c[:, :-w]) / w


def dilate(mask, g):
    if g <= 0:
        return mask
    c = np.cumsum(np.pad(mask.astype(np.int32), ((0, 0), (g + 1, g))), axis=1)
    return (c[:, 2 * g + 1:] - c[:, :-(2 * g + 1)]) > 0


def envelope_keep(x, window, factor, q, guard):
    env = np.sqrt(moving_average(x.astype(np.float64) ** 2, window))
    flagged = env > factor * np.percentile(env, q, axis=1, keepdims=True)
    return ~dilate(flagged, guard)


def gate_keep(dt, smooth, thr, guard):
    s = moving_average(dt, smooth)
    return ~dilate(s < thr * np.percentile(s, 95, axis=1, keepdims=True), guard)


def oracle_keep(burst):
    return ~dilate(burst, ORACLE_GUARD)


def estimates(x, x_clean, burst):
    n = x.shape[1]
    x = x.astype(np.float64)
    window = blackman_harris(n)
    ones = np.ones_like(x)
    tuned = envelope_keep(x, **TUNED_DETECTOR)
    freq = {
        "fft": fft_peak(x, n, window, interp=False),
        "fft_interp": fft_peak(x, 16 * n, window, interp=True),
        "fft512_interp": fft_peak(x, n, window, interp=True),
        "blank_fft512": fft_peak(x * tuned, n, window, interp=False),
        "blank_fft512_interp": fft_peak(x * tuned, n, window, interp=True),
        "ls": ls_estimate(x, ones),
        "mask_ls": ls_estimate(x, envelope_keep(x, **DEFAULT_DETECTOR).astype(np.float64)),
        "mask_ls_tuned": ls_estimate(x, tuned.astype(np.float64)),
        "oracle_mask": ls_estimate(x, oracle_keep(burst).astype(np.float64)),
        "oracle_ls": ls_estimate(x_clean, ones),
    }
    return {k: CFG.freq_to_range(freq[k]) for k in freq}


def classical_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snrs", type=float, nargs="+", default=[0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0])
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("runs", "classic"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for snr in args.snrs:
        ts = load_or_make_testset(args.data, snr, args.n_test)
        out = {}
        print(f"SNR {snr:g} dB")
        for c in COND_NAMES:
            est = estimates(ts[f"{c}/x"], ts[f"{c}/x_clean"], ts[f"{c}/burst"])
            R = ts[f"{c}/R"].astype(np.float64)
            out[f"{c}/R"] = R
            for k in est:
                out[f"{c}/{k}"] = est[k]
            line = "  ".join(f"{k} {np.sqrt(np.mean((est[k] - R) ** 2)):7.3f}" for k in est)
            print(f"  {c:12s} {line}", flush=True)
        np.savez_compressed(os.path.join(args.out, f"classic_snr{snr:g}_n{args.n_test}.npz"), **out)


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
    eps = args.get("oracle_gate") or None
    if not eps:
        return {}
    return {"gate": dilate(burst, args.get("oracle_guard") or 16), "gate_eps": eps,
            "gate_out": args.get("oracle_out") or None}


@torch.no_grad()
def predict(model, x, dev, batch=250, gate=None, decay_fill=None, **kwargs):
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
    lg = np.asarray(log_ratios, float)
    m = lg.mean()
    h = T_975[len(lg) - 1] * lg.std(ddof=1) / math.sqrt(len(lg))
    return {"geo": math.exp(m), "lo": math.exp(m - h), "hi": math.exp(m + h)}


def ratio_text(log_ratios, d=2):
    lg = np.asarray(log_ratios, float)
    span = f"{np.exp(lg.min()):.{d}f}-{np.exp(lg.max()):.{d}f}"
    if len(lg) < 2:
        return f"{span} (n=1)"
    iv = interval(lg)
    return f"{span} per seed; geo {iv['geo']:.{d}f} [{iv['lo']:.{d}f}, {iv['hi']:.{d}f}] (n={len(lg)})"


def seed_log_ratio(a, b):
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


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS + BASELINES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--snr", type=float, default=12.0, help="training SNR (dB)")
    ap.add_argument("--snr-mix", type=float, nargs="+", default=None,
                    help="mixed-SNR training: these SNRs in equal shares, assigned to records at random")
    ap.add_argument("--train-clean", action="store_true", help="train without interference")
    ap.add_argument("--p-interf", type=float, default=0.5, help="share of training records with interference")
    ap.add_argument("--select-b", action="store_true", help="input-dependent input matrix")
    ap.add_argument("--inject", choices=["zoh", "euler"], default="zoh")
    ap.add_argument("--readout", choices=["power", "last"], default="power")
    ap.add_argument("--dt-kernel", type=int, default=7, help="kernel length of the step-size network")
    ap.add_argument("--dt-lookahead", type=int, default=0, help="samples the step-size network sees ahead")
    ap.add_argument("--dt-lr-mult", type=float, default=1.0, help="learning-rate factor of the step-size network")
    ap.add_argument("--dt-init", type=float, default=1.0, help="Mamba-style initial step size")
    ap.add_argument("--oracle-gate", type=float, default=0.0, help="step size inside the true burst; 0 = off")
    ap.add_argument("--oracle-guard", type=int, default=16, help="samples added on each side of the burst")
    ap.add_argument("--oracle-out", type=float, default=0.0, help="step size outside the burst; 0 = network")
    ap.add_argument("--save-epochs", type=int, nargs="*", default=[], help="also save these epochs (0 = initial)")
    ap.add_argument("--no-eval", action="store_true", help="skip the test evaluation")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--n-train", type=int, default=6000, help="new records per epoch")
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--eval-snrs", type=float, nargs="+", default=[6.0, 12.0, 18.0])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="retrain a finished run")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 2
        args.patience = 2
        args.n_train = 256
        args.n_val = 256
        args.n_test = 200
        args.data = os.path.join(args.data, "smoke")
    if args.tag is None:
        args.tag = default_tag(args)
    return args


def default_tag(args):
    if args.snr_mix:
        tag = f"snrmix{min(args.snr_mix):g}-{max(args.snr_mix):g}"
        if args.n_train != 6000:
            tag += f"_n{args.n_train}"
    else:
        tag = f"snr{args.snr:g}"
    parts = [
        (args.train_clean, "_cleantrain"),
        (args.select_b, "_selb"),
        (args.inject == "euler", "_euler"),
        (args.dt_lr_mult != 1.0, f"_dtlr{args.dt_lr_mult:g}"),
        (args.dt_init != 1.0, f"_dtinit{args.dt_init:g}"),
        (bool(args.oracle_gate), f"_oracle{args.oracle_gate:g}"),
        (bool(args.oracle_gate and args.oracle_out), f"_out{args.oracle_out:g}"),
        (args.dt_kernel != 7, f"_k{args.dt_kernel}"),
        (bool(args.dt_lookahead), f"_la{args.dt_lookahead}"),
        (args.smoke, "_smoke"),
    ]
    for part in parts:
        if part[0]:
            tag += part[1]
    return tag


def make_optimizer(model, args):
    ssm_ids = {id(p) for p in model.ssm_params()}
    dt_ids = {id(p) for p in model.dt_params()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) in ssm_ids], "weight_decay": 0.0},
        {"params": [p for p in model.parameters() if id(p) not in ssm_ids | dt_ids], "weight_decay": args.wd},
    ]
    if dt_ids:
        groups.append({"params": [p for p in model.parameters() if id(p) in dt_ids], "weight_decay": args.wd,
                       "lr": args.lr * args.dt_lr_mult})
    return torch.optim.AdamW(groups, lr=args.lr)


def snr_draw(args, rng, n):
    if not args.snr_mix:
        return args.snr
    s = np.resize(np.asarray(args.snr_mix, dtype=np.float64), n)
    rng.shuffle(s)
    return s


def gate_settings(args, burst):
    if not args.oracle_gate:
        return {}
    out = {"gate": dilate(burst, args.oracle_guard), "gate_eps": args.oracle_gate}
    if args.oracle_out:
        out["gate_out"] = args.oracle_out
    return out


def copy_state(model, cpu=False):
    state = model.state_dict()
    if cpu:
        return {k: state[k].detach().cpu() for k in state}
    return {k: state[k].detach().clone() for k in state}


def train(model, args, dev, run_path):
    p_interf = args.p_interf
    if args.train_clean:
        p_interf = 0.0
    optimizer = make_optimizer(model, args)
    val_snr = snr_draw(args, np.random.default_rng(VAL_SEED + 1), args.n_val)
    val = generate(np.random.default_rng(VAL_SEED), args.n_val, val_snr, p_interf=p_interf)
    val_gate = gate_settings(args, val["burst"])
    data_rng = np.random.default_rng(args.seed)

    def snapshot(epoch):
        if epoch in args.save_epochs:
            state = copy_state(model, cpu=True)
            torch.save({"state_dict": state, "args": vars(args), "epoch": epoch},
                       os.path.join(run_path, f"ckpt_ep{epoch}.pt"))

    snapshot(0)
    best = float("inf")
    best_state = None
    bad = 0
    n_skip = 0
    epoch = 0
    with open(os.path.join(run_path, "log.csv"), "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_rmse_m", "val_dt_mean", "sec"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            snr = snr_draw(args, data_rng, args.n_train)
            d = generate(data_rng, args.n_train, snr, p_interf=p_interf)
            X = torch.from_numpy(d["x"]).to(dev)
            Y = torch.from_numpy(to_norm(d["R"])).to(dev)
            gate = gate_settings(args, d["burst"])
            if gate:
                gate["gate"] = torch.from_numpy(gate["gate"]).to(dev)
            model.train()
            total = 0.0
            for i in range(0, args.n_train, args.bs):
                kwargs = dict(gate)
                if gate:
                    kwargs["gate"] = gate["gate"][i:i + args.bs]
                y = model(X[i:i + args.bs], **kwargs)
                loss = torch.mean((y - Y[i:i + args.bs]) ** 2)
                if not torch.isfinite(loss):
                    n_skip += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(y)
            out = predict(model, val["x"], dev, **val_gate)
            val_rmse = rmse(out["pred"].astype(np.float64) - val["R"])
            writer.writerow([epoch, total / args.n_train, val_rmse, float(out["dt"].mean()),
                             round(time.time() - t0, 2)])
            log.flush()
            mark = ""
            if val_rmse < best:
                best = val_rmse
                bad = 0
                mark = " *"
                best_state = copy_state(model)
            else:
                bad += 1
            print(f"epoch {epoch:3d} loss {total / args.n_train:.4f} val {val_rmse:7.3f} m "
                  f"dt {out['dt'].mean():.3f} ({time.time() - t0:.1f} s){mark}", flush=True)
            snapshot(epoch)
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}")
                break
    if best_state is None:
        best_state = copy_state(model)
    return {"best_state": best_state, "best": best, "epochs": epoch, "skipped": n_skip}


def evaluate(model, args, dev):
    rmse_learned = {}
    rmse_dt1 = {}
    fixed_dt = args.variant not in BASELINES and args.variant != "lti"
    for snr in args.eval_snrs:
        ts = load_or_make_testset(args.data, snr, args.n_test)
        key = f"{snr:g}"
        rmse_learned[key] = {}
        rmse_dt1[key] = {}
        for c in COND_NAMES:
            x = ts[f"{c}/x"]
            R = ts[f"{c}/R"]
            pred = predict(model, x, dev, **gate_settings(args, ts[f"{c}/burst"]))["pred"]
            pred1 = pred
            if fixed_dt:
                pred1 = predict(model, x, dev, force_dt=1.0)["pred"]
            rmse_learned[key][c] = rmse(pred.astype(np.float64) - R)
            rmse_dt1[key][c] = rmse(pred1.astype(np.float64) - R)
        line = ", ".join(f"{c} {rmse_learned[key][c]:.2f}" for c in COND_NAMES)
        print(f"test SNR {key} dB: {line}")
    return {"rmse": rmse_learned, "rmse_dt1": rmse_dt1}


def train_main():
    args = parse_args()
    run_path = os.path.join(args.out, args.tag, f"{args.variant}_s{args.seed}")
    os.makedirs(run_path, exist_ok=True)
    if os.path.exists(os.path.join(run_path, "summary.json")) and not args.force:
        print(f"skip {run_path}: already finished")
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = build_model(vars(args)).to(dev)
    print(f"{args.variant} seed {args.seed}: {n_params(model)} parameters on {dev} -> {run_path}")
    result = train(model, args, dev, run_path)
    model.load_state_dict(result["best_state"])
    torch.save({"state_dict": result["best_state"], "args": vars(args)}, os.path.join(run_path, "ckpt.pt"))
    oracle_on = bool(args.oracle_gate)
    summary = {
        "variant": args.variant, "seed": args.seed, "tag": args.tag, "params": n_params(model),
        "best_val_rmse": result["best"], "epochs_run": result["epochs"],
        "skipped_nonfinite_steps": result["skipped"], "oracle_gate": args.oracle_gate,
        "oracle_guard": args.oracle_guard if oracle_on else None,
        "oracle_out": args.oracle_out if (oracle_on and args.oracle_out) else None,
        "rmse": {}, "rmse_dt1": {},
    }
    if args.no_eval:
        summary["saved_epochs"] = sorted(args.save_epochs)
    else:
        summary.update(evaluate(model, args, dev))
    with open(os.path.join(run_path, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


PLACEMENTS = ["selective", "decoupled", "decay_sel", "rot_sel"]
ORACLE = ["--oracle-gate", "0.01", "--oracle-out", "1"]
MIXED_SNRS = [str(x) for x in range(0, 22, 3)]
MIXED = ["--snr-mix"] + MIXED_SNRS + ["--n-train", "10000", "--eval-snrs"] + MIXED_SNRS
LOOKAHEAD = ["--dt-kernel", "23", "--dt-lookahead", "16"]
WIDE = ["--dt-kernel", "23"]
TRAJECTORY_EPOCHS = ["0", "1", "2", "3", "5", "10", "20", "30"]


def jobs(variants, seeds, extra=None):
    out = []
    for s in seeds:
        for v in variants:
            out.append(["--variant", v, "--seed", str(s)] + (extra or []))
    return out


def experiment_list():
    trajectory = ["--tag", "snr12_traj", "--epochs", "30", "--patience", "1000", "--no-eval", "--save-epochs"]
    return {
        "placements": jobs(PLACEMENTS, SEEDS5),
        "lti": jobs(["lti"], SEEDS5),
        "clean_training": jobs(["lti", "selective", "decoupled"], SEEDS3, ["--train-clean"]),
        "training_snr": jobs(["selective", "decoupled"], SEEDS3, ["--snr", "6"])
        + jobs(["selective", "decoupled"], SEEDS3, ["--snr", "18"]),
        "fairness": jobs(["selective"], SEEDS3, ["--dt-lr-mult", "0.1"])
        + jobs(["selective"], SEEDS3, ["--dt-init", "0.01"]),
        "oracle_inside": jobs(["selective", "decoupled"], SEEDS3, ["--oracle-gate", "0.01"]),
        "oracle": jobs(PLACEMENTS, SEEDS3, ORACLE),
        "trajectories": jobs(PLACEMENTS, SEEDS3, trajectory + TRAJECTORY_EPOCHS),
        "final_state": jobs(PLACEMENTS, SEEDS3, ["--readout", "last", "--tag", "snr12_last"])
        + jobs(PLACEMENTS, SEEDS3, ["--readout", "last"] + ORACLE + ["--tag", "snr12_oracle0.01_out1_last"]),
        "euler": jobs(PLACEMENTS, SEEDS5, ["--inject", "euler"])
        + jobs(PLACEMENTS, SEEDS3, ["--inject", "euler"] + ORACLE),
        "input_matrix": jobs(["selective", "decoupled"], SEEDS3, ["--select-b"]),
        "lookahead": jobs(["decoupled", "selective"], SEEDS3, LOOKAHEAD) + jobs(["decoupled"], SEEDS3, WIDE)
        + jobs(["decoupled"], SEEDS3, ["--snr", "6"] + LOOKAHEAD) + jobs(["decoupled"], SEEDS3, ["--snr", "6"] + WIDE),
        "baselines": jobs(["cnn", "gru", "tfm", "resnet", "mlp"], SEEDS3),
        "mixed": jobs(["decoupled", "selective", "resnet", "mlp256", "gru", "tfm", "cnn"], SEEDS3, MIXED)
        + jobs(["decoupled"], SEEDS3, MIXED + LOOKAHEAD) + jobs(["decoupled"], SEEDS3, MIXED + WIDE),
        "mamba3": jobs(["m3_sel", "m3_dec", "m3_selA", "m3_decA", "m3_selS", "m3_decS"], SEEDS3,
                       ["--tag", "snr12_m3"]),
        "sparc": jobs(["sparc", "sparc_nc", "sparc_st", "sparc_ro"], SEEDS3, ["--tag", "snr12_sparc"])
        + jobs(["sparc", "sparc_nc", "sparc_st", "sparc_ro"], SEEDS3, MIXED),
    }


def run_queue(job_args, workers):
    q = queue.Queue()
    for j in job_args:
        q.put(j)
    os.makedirs("logs", exist_ok=True)
    lock = threading.Lock()
    done = [0]
    t_start = time.time()

    def worker():
        while True:
            try:
                args = q.get_nowait()
            except queue.Empty:
                return
            name = "_".join(a.lstrip("-") for a in args[:4])
            with open(os.path.join("logs", f"{name}_{time.time_ns()}.log"), "w") as log:
                code = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "train"] + args, stdout=log,
                                       stderr=subprocess.STDOUT)
            with lock:
                done[0] += 1
                hours = (time.time() - t_start) / 3600
                print(f"{done[0]}/{len(job_args)} {' '.join(args)} exit {code} ({hours:.2f} h)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for t in threads:
        t.start()
        time.sleep(5)
    for t in threads:
        t.join()


def experiments_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="experiments to run, or all")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    table = experiment_list()
    if args.list or not args.names:
        for name in table:
            print(f"{name:15s} {len(table[name]):3d} runs")
        return
    names = list(table) if args.names == ["all"] else args.names
    selected = []
    for name in names:
        selected += table[name]
    run_queue(selected, args.workers)


COMMANDS = {"train": train_main, "experiments": experiments_main, "classical": classical_main}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python fmcw_simulator.py {train,experiments,classical} [options]")
        return
    command = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    COMMANDS[command]()


if __name__ == "__main__":
    main()
