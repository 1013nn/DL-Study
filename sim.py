"""FMCW beat-signal simulator.

One static target and an optional crossing-chirp interferer are simulated at 1.024 MHz, filtered by a 129-tap
low-pass filter, and decimated to 512 real samples at 512 kHz. The SNR is the per-sample SNR after the filter,
and the SIR is the power ratio over the whole filtered record.
"""
import os
from dataclasses import dataclass

import numpy as np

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
    """Hamming-windowed sinc low-pass filter with unit DC gain."""
    n = np.arange(cfg.ntaps) - (cfg.ntaps - 1) / 2
    wc = 2 * cfg.f_cut / cfg.fs_sim
    h = wc * np.sinc(wc * n) * np.hamming(cfg.ntaps)
    return h / h.sum()


LPF = lpf_taps()


def lpf_decimate(x, cfg=CFG, h=LPF):
    """Zero-phase FIR filtering along the last axis, then decimation."""
    n = x.shape[-1]
    length = n + len(h) - 1
    nfft = 1 << (length - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)
    delay = (len(h) - 1) // 2
    return y[..., delay:delay + n][..., ::cfg.dec]


def interference_taper(f_inst):
    """One up to 300 kHz, a squared cosine down to zero at 450 kHz (stands in for the analog anti-alias filter)."""
    ramp = np.cos(0.5 * np.pi * (f_inst - TAPER_START) / (TAPER_STOP - TAPER_START)) ** 2
    return np.where(f_inst <= TAPER_START, 1.0, np.where(f_inst >= TAPER_STOP, 0.0, ramp))


def generate(rng, n, snr_db, sir_db=None, duty=None, p_interf=1.0,
             sir_range=(-20.0, 0.0), duty_range=(0.1, 0.5), cfg=CFG):
    """Generate n records.

    snr_db may be one value or one value per record. sir_db and duty are fixed values, or None to draw them from
    the ranges. Returns x (with interference), x_clean (same target and noise without interference), R, the nominal
    burst mask, has_interf, sir, and duty.
    """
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
    """Fixed test records shared by every model and every classical estimator."""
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
