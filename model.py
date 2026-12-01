import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PLACEMENTS = ("selective", "decoupled", "decay_sel", "rot_sel", "lti")
M3 = ("m3_sel", "m3_dec", "m3_selA", "m3_decA", "m3_selS", "m3_decS")
M3_DECAY = ("m3_selA", "m3_decA", "m3_selS", "m3_decS")
SPARC = ("sparc", "sparc_nc", "sparc_st", "sparc_ro")
VARIANTS = PLACEMENTS + M3 + SPARC
DECAY_MAX = 2.5
LN2 = math.log(2.0)


def cumsum_scan(s, u, chunk=32):
    batch = u.shape[0]
    length = u.shape[1]
    modes = u.shape[2]
    s = s.expand(batch, length, modes)
    pad = (-length) % chunk
    if pad:
        s = torch.cat([s, torch.zeros(batch, pad, modes, dtype=s.dtype, device=s.device)], 1)
        u = torch.cat([u, torch.zeros(batch, pad, modes, dtype=u.dtype, device=u.device)], 1)
    n_chunks = (length + pad) // chunk
    s = s.reshape(batch, n_chunks, chunk, modes)
    u = u.reshape(batch, n_chunks, chunk, modes)
    c = torch.cumsum(s, dim=2)
    ec = torch.exp(c)
    local = ec * torch.cumsum(torch.exp(-c) * u, dim=2)
    carry = []
    h_prev = torch.zeros(batch, modes, dtype=u.dtype, device=u.device)
    for k in range(n_chunks):
        carry.append(h_prev)
        h_prev = local[:, k, -1] + ec[:, k, -1] * h_prev
    h = local + ec * torch.stack(carry, dim=1)[:, :, None, :]
    return h.reshape(batch, n_chunks * chunk, modes)[:, :length]


def sequential_scan(s, u):
    batch = u.shape[0]
    length = u.shape[1]
    modes = u.shape[2]
    s = s.expand(batch, length, modes)
    h = torch.zeros(batch, modes, dtype=u.dtype, device=u.device)
    out = []
    for n in range(length):
        h = torch.exp(s[:, n]) * h + u[:, n]
        out.append(h)
    return torch.stack(out, dim=1)


def mean_outside(value, mask):
    keep = ~mask[..., None]
    ref = (value * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp(min=1)
    return torch.where(keep, value, ref.expand_as(value))


class SSMRanger(nn.Module):

    def __init__(self, variant, n_modes=32, conv_ch=16, conv_k=7, hidden=64, alpha0=0.005, f_lo=10e3,
                 f_hi=100e3, fs=512e3, select_b=False, chunk=32, dt_init=1.0, readout="power",
                 dt_lookahead=0, inject="zoh"):
        super().__init__()
        assert variant in VARIANTS
        assert inject in ("zoh", "euler")
        assert readout in ("power", "last")
        assert 0 <= dt_lookahead < conv_k
        self.variant = variant
        self.chunk = chunk
        self.dt_init = dt_init
        self.dt_div = LN2 * dt_init
        self.select_b = select_b and variant != "lti"
        self.inject = inject
        self.readout = readout
        self.dt_lookahead = dt_lookahead
        self.trace = None
        self.log_alpha = nn.Parameter(torch.full((n_modes,), math.log(alpha0)))
        self.omega = nn.Parameter(2 * math.pi * torch.linspace(f_lo, f_hi, n_modes) / fs)
        self.b_re = nn.Parameter(torch.ones(n_modes))
        self.b_im = nn.Parameter(torch.zeros(n_modes))
        if inject == "euler":
            with torch.no_grad():
                a0 = torch.complex(-torch.exp(self.log_alpha), self.omega)
                k1 = (torch.exp(a0) - 1) / a0
                self.b_re.copy_(k1.real)
                self.b_im.copy_(k1.imag)
        if variant != "lti":
            self.conv_k = conv_k
            self.conv = nn.Conv1d(1, conv_ch, conv_k)
            self.to_dt = nn.Linear(conv_ch, 1)
            nn.init.normal_(self.to_dt.weight, std=1e-2)
            nn.init.zeros_(self.to_dt.bias)
            if dt_init != 1.0:
                nn.init.constant_(self.to_dt.bias, math.log(math.expm1(dt_init * LN2)))
            if self.select_b:
                self.to_b = nn.Linear(conv_ch, 2 * n_modes)
                nn.init.zeros_(self.to_b.weight)
                nn.init.zeros_(self.to_b.bias)
        self.norm = nn.LayerNorm(n_modes)
        self.head = nn.Sequential(nn.Linear(n_modes, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 1))
        if variant in M3:
            self.to_theta = nn.Linear(conv_ch, n_modes)
            self.to_lam = nn.Linear(conv_ch, 1)
            for layer in (self.to_theta, self.to_lam):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        if variant in M3_DECAY:
            n_out = 1 if variant.endswith("S") else n_modes
            self.to_alpha = nn.Linear(conv_ch, n_out)
            nn.init.zeros_(self.to_alpha.weight)
            nn.init.zeros_(self.to_alpha.bias)
        if variant in SPARC:
            self.to_cd = nn.Linear(conv_ch, 2)
            nn.init.normal_(self.to_cd.weight, std=1e-2)
            nn.init.zeros_(self.to_cd.bias)
            self.w_s = nn.Parameter(torch.randn(n_modes))
            self.w_v = nn.Parameter(torch.randn(n_modes))

    def ssm_params(self):
        return [self.log_alpha, self.omega, self.b_re, self.b_im]

    def dt_params(self):
        if self.variant == "lti":
            return []
        return list(self.conv.parameters()) + list(self.to_dt.parameters())

    def step_size(self, x, gate, gate_eps, gate_out, dt_mul):
        if self.variant == "lti":
            dt = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
            return {"dt": dt, "feat": None}
        pad_left = self.conv_k - 1 - self.dt_lookahead
        feat = F.silu(self.conv(F.pad(x[:, None, :], (pad_left, self.dt_lookahead)))).transpose(1, 2)
        dt = F.softplus(self.to_dt(feat)) / self.dt_div
        if gate is not None:
            if gate_out is not None:
                dt = torch.full_like(dt, float(gate_out))
            dt = dt.masked_fill(gate[..., None], float(gate_eps))
        if dt_mul is not None:
            dt = dt * dt_mul[..., None]
        return {"dt": dt, "feat": feat}

    def placement_exponent(self, a_mat, alpha, omega, dt, dt_decay):
        if self.variant in ("decoupled", "lti"):
            return a_mat[None, None, :]
        if self.variant == "selective":
            return torch.complex(-alpha * dt_decay, omega * dt)
        if self.variant == "decay_sel":
            re = -alpha * dt_decay
            return torch.complex(re, omega.expand_as(re))
        im = omega * dt
        return torch.complex((-alpha).expand_as(im), im)

    def m3_update(self, x, feat, alpha, omega, dt, dt_decay, b_mat):
        theta = omega + self.to_theta(feat)
        lam = torch.sigmoid(self.to_lam(feat))
        coupled = self.variant in ("m3_sel", "m3_selA", "m3_selS")
        if coupled:
            im = theta * dt
        else:
            im = theta
        if self.variant in M3_DECAY:
            alpha_n = alpha * torch.exp(self.to_alpha(feat).clamp(-10.0, 10.0))
            if coupled:
                re = -(alpha_n * dt_decay).clamp(max=DECAY_MAX)
            else:
                re = -alpha_n.clamp(max=DECAY_MAX)
        elif coupled:
            re = -alpha * dt_decay
        else:
            re = (-alpha).expand_as(im)
        s = torch.complex(re, im)
        x_prev = F.pad(x, (1, 0))[:, :x.shape[1]]
        u = b_mat * dt * (lam * x[..., None] + (1 - lam) * torch.exp(s) * x_prev[..., None])
        diag = {"angle": im.detach(), "lam": lam.detach(), "decay": (-s.real).expand_as(im).detach()}
        return {"s": s, "u": u, "diag": diag}

    def sparc_update(self, x, feat, a_mat, alpha, omega, b_mat, controls_off, decay_fill):
        cd = torch.tanh(self.to_cd(feat))
        if controls_off:
            cd = torch.zeros_like(cd)
        c = cd[..., :1]
        d = cd[..., 1:]
        decay = alpha * torch.exp(c)
        rho = torch.exp(-decay)
        decay_tr = decay
        if decay_fill is not None:
            decay_tr = alpha * mean_outside(torch.exp(c), decay_fill)
        if self.variant == "sparc":
            phase = omega + (1 - rho) * d
        elif self.variant == "sparc_nc":
            phase = omega + d.expand_as(decay)
        else:
            phase = omega.expand_as(decay)
        if self.variant == "sparc_st":
            s = a_mat[None, None, :]
        else:
            s = torch.complex(-decay_tr, phase)
        norm = torch.sqrt((1 - rho ** 2) / (1 - torch.exp(-2 * alpha)))
        write = norm * 2 * torch.sigmoid(self.w_s * d + self.w_v * c)
        kappa1 = (torch.exp(a_mat) - 1) / a_mat
        u = kappa1 * b_mat * write * x[..., None]
        diag = {"c": c.detach(), "d": d.detach(), "write": write.detach(),
                "dphase": (phase - omega).detach(), "decay": decay.detach()}
        return {"s": s, "u": u, "diag": diag, "dt": write.mean(-1, keepdim=True)}

    def forward(self, x, force_dt=None, gate=None, gate_eps=0.01, gate_out=None, dt_mul=None, decay_fill=None,
                trace=False):
        x = x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-12)
        alpha = torch.exp(self.log_alpha)
        omega = self.omega
        a_mat = torch.complex(-alpha, omega)
        b_mat = torch.complex(self.b_re, self.b_im)[None, None, :]
        step = self.step_size(x, gate, gate_eps, gate_out, dt_mul)
        dt = step["dt"]
        feat = step["feat"]
        if self.select_b:
            g = self.to_b(feat)
            n_modes = a_mat.shape[0]
            b_mat = b_mat * (1 + torch.complex(g[..., :n_modes], g[..., n_modes:]))
        if force_dt is not None:
            dt = torch.full_like(dt, float(force_dt))
        dt_decay = dt
        if decay_fill is not None:
            dt_decay = mean_outside(dt, decay_fill)
        diag = {}
        if self.variant in M3:
            update = self.m3_update(x, feat, alpha, omega, dt, dt_decay, b_mat)
            s = update["s"]
            u = update["u"]
            diag = update["diag"]
        elif self.variant in SPARC:
            update = self.sparc_update(x, feat, a_mat, alpha, omega, b_mat, force_dt is not None, decay_fill)
            s = update["s"]
            u = update["u"]
            diag = update["diag"]
            dt = update["dt"]
        else:
            s = self.placement_exponent(a_mat, alpha, omega, dt, dt_decay)
            if self.inject == "euler":
                u = dt * b_mat * x[..., None]
            else:
                u = (torch.exp(a_mat * dt) - 1) / a_mat * b_mat * x[..., None]
        h = cumsum_scan(s, u, self.chunk)
        if self.readout == "last":
            p = torch.log(h[:, -1].real ** 2 + h[:, -1].imag ** 2 + 1e-6)
        else:
            p = torch.log(torch.mean(h.real ** 2 + h.imag ** 2, dim=1) + 1e-6)
        y = self.head(self.norm(p)).squeeze(-1)
        if trace:
            self.trace = {"dt": dt.squeeze(-1).detach(), "state": h.detach()}
            self.trace.update(diag)
        return y


def n_params(model):
    return sum(p.numel() for p in model.parameters())


BASELINES = ("cnn", "gru", "tfm", "resnet", "mlp", "mlp256")


def head(n_feat, hidden=64):
    return nn.Sequential(nn.Linear(n_feat, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Linear(hidden, 1))


class Baseline(nn.Module):

    def ssm_params(self):
        return []

    def dt_params(self):
        return []

    def features(self, x):
        raise NotImplementedError

    def forward(self, x, trace=False, **kwargs):
        x = x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-12)
        y = self.head(self.norm(self.features(x))).squeeze(-1)
        if trace:
            self.trace = {"dt": torch.ones_like(x)}
        return y


class CNNRanger(Baseline):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(1, 24, 15, padding=7)
        self.c2 = nn.Conv1d(24, 32, 5, stride=2, padding=2)
        self.norm = nn.LayerNorm(64)
        self.head = head(64)

    def features(self, x):
        h = F.gelu(self.c2(F.gelu(self.c1(x[:, None, :]))))
        return torch.cat([h.mean(-1), h.amax(-1)], dim=-1)


class GRURanger(Baseline):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(1, 32, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.head = head(64)

    def features(self, x):
        out = self.rnn(x[..., None])
        h = out[0]
        last = out[1]
        return torch.cat([h.mean(1), last[0]], dim=-1)


class TfmRanger(Baseline):
    def __init__(self, patch=16, d=32, n_tok=32):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))
        nn.init.normal_(self.pos, std=0.02)
        self.enc = nn.TransformerEncoderLayer(d, 4, 64, dropout=0.0, activation="gelu", batch_first=True,
                                              norm_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = head(d)

    def features(self, x):
        tokens = x.view(x.shape[0], x.shape[1] // self.patch, self.patch)
        return self.enc(self.embed(tokens) + self.pos).mean(1)


class ResBlock(nn.Module):

    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = None
        if cin != cout or stride != 1:
            self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm1d(cout))

    def forward(self, h):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(h)))))
        if self.skip is None:
            return F.relu(y + h)
        return F.relu(y + self.skip(h))


class ResNetRanger(Baseline):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 16, 15, padding=7, bias=False), nn.BatchNorm1d(16), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock(16, 16, 3, 1), ResBlock(16, 24, 3, 2), ResBlock(24, 24, 3, 2))
        self.norm = nn.LayerNorm(48)
        self.head = head(48)

    def features(self, x):
        h = self.blocks(self.stem(x[:, None, :]))
        return torch.cat([h.mean(-1), h.amax(-1)], dim=-1)


class MLPRanger(Baseline):
    def __init__(self, n=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 24), nn.GELU(), nn.Linear(24, 32), nn.GELU())
        self.norm = nn.LayerNorm(32)
        self.head = head(32)

    def features(self, x):
        return self.net(x)


class MLP256Ranger(Baseline):
    def __init__(self, n=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        self.norm = nn.Identity()
        self.head = nn.Linear(64, 1)

    def features(self, x):
        return self.net(x)


def make_baseline(name):
    classes = {"cnn": CNNRanger, "gru": GRURanger, "tfm": TfmRanger, "resnet": ResNetRanger, "mlp": MLPRanger,
               "mlp256": MLP256Ranger}
    return classes[name]()


def main():
    torch.manual_seed(0)
    s = torch.complex(-torch.rand(3, 100, 8) * 2.5, torch.rand(3, 100, 8) * 3)
    u = torch.randn(3, 100, 8, dtype=torch.complex64)
    ref = sequential_scan(s, u)
    err = ((cumsum_scan(s, u, 16) - ref).abs().max() / ref.abs().max()).item()
    print(f"scan: max relative error against the sequential loop {err:.1e}")
    assert err < 1e-4
    x = torch.randn(4, 512)
    for v in VARIANTS:
        m = SSMRanger(v)
        y = m(x, trace=True)
        y.sum().backward()
        print(f"{v:10s} parameters {n_params(m):5d}  mean dt {m.trace['dt'].mean().item():.3f}")
    print("ok")


if __name__ == "__main__":
    main()
