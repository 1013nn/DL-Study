"""Neural baselines trained with the same pipeline as the SSM.

Each model maps the RMS-normalized record to a feature vector and uses the same head as the SSM (layer norm, two
hidden layers of 64 units), except mlp256, whose last linear layer is its head.

    cnn      two convolutions (kernels 15 and 5), mean and max over time
    gru      GRU with 32 units, mean over time and last state
    tfm      one pre-norm Transformer layer on 32 patches of 16 samples
    resnet   stem convolution and three residual blocks, mean and max over time
    mlp      512 -> 24 -> 32
    mlp256   512 -> 256 -> 64 -> 1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BASELINES = ("cnn", "gru", "tfm", "resnet", "mlp", "mlp256")


def head(n_feat, hidden=64):
    return nn.Sequential(nn.Linear(n_feat, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Linear(hidden, 1))


class Baseline(nn.Module):
    """Shared interface with SSMRanger; the step size is reported as one."""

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
    """conv-BN-ReLU-conv-BN plus the identity, or a 1x1 conv-BN when the shape changes, then ReLU."""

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
