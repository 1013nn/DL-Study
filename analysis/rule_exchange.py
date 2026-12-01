"""Exchange of the transition rule inside the oracle gate on frozen weights (no retraining).

    python -m analysis.rule_exchange      -> results/rule_exchange.json and .txt

Weights trained with the oracle gate (runs/snr12_oracle0.01_out1, three seeds per placement) are run with each of
the four placement rules inside the same gate. The injection and all weights are unchanged. Per seed, the geometric
mean over the six interference conditions of RMSE(rule) / RMSE(decay and rotation both run at the full rate).
Also: RMSE on the same records with the interference removed.
"""
import numpy as np

import sim
from common import SEEDS3
from common import device
from common import dilate
from common import load_run
from common import predict
from common import rmse
from common import value_range
from common import write_json
from common import write_text

TAG = "snr12_oracle0.01_out1"
PLACEMENTS = ("selective", "rot_sel", "decay_sel", "decoupled")
RULES = {"rot_sel": "slow only the rotation", "decay_sel": "slow only the decay", "selective": "slow both"}
GUARD = 16


def exchange(dev):
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    out = {}
    for w in PLACEMENTS:
        for s in SEEDS3:
            model = load_run(TAG, w, s, dev)
            for c in sim.COND_NAMES:
                x = ts[f"{c}/x"]
                R = ts[f"{c}/R"]
                gate = dilate(ts[f"{c}/burst"], GUARD)
                for rule in PLACEMENTS:
                    model.variant = rule
                    pred = predict(model, x, dev, gate=gate, gate_eps=0.01, gate_out=1.0)["pred"]
                    out.setdefault(f"{w}|{c}|{rule}", []).append(rmse(pred - R))
                model.variant = w
                if c == "clean":
                    clean = out[f"{w}|{c}|{w}"][-1]
                else:
                    pred = predict(model, ts[f"{c}/x_clean"], dev, gate=np.zeros_like(gate), gate_eps=0.01,
                                   gate_out=1.0)["pred"]
                    clean = rmse(pred - R)
                out.setdefault(f"{w}|{c}|interference_removed", []).append(clean)
            print(f"{w} seed {s} done", flush=True)
    return out


def per_seed_geo(table, key_a, key_b):
    """Per seed, geometric mean over the six interference conditions of table[key_a] / table[key_b]."""
    ratios = np.array([[table[key_a.format(c=c)][i] / table[key_b.format(c=c)][i] for c in sim.INTERFERED]
                       for i in range(len(SEEDS3))])
    return np.exp(np.log(ratios).mean(1))


def main():
    dev = device()
    table = exchange(dev)
    write_json("rule_exchange.json", {"seeds": SEEDS3, "rmse": table})
    lines = ["== exchange of the rule inside the oracle gate, test SNR 12 dB",
             "per seed: geometric mean over the six interference conditions of RMSE(rule) / RMSE(both run)"]
    for w in PLACEMENTS:
        for rule in RULES:
            g = per_seed_geo(table, f"{w}|{{c}}|{rule}", f"{w}|{{c}}|decoupled")
            geo = np.exp(np.log(g).mean())
            lines.append(f"weights {w:10s} {RULES[rule]:22s}: {value_range(g)} per seed {np.round(g, 3)} "
                         f"(geometric mean {geo:.2f})")
    lines += ["", "== the same records with the interference removed (dt = 1, the trained weights)"]
    removed = {}
    for w in PLACEMENTS:
        removed[w] = np.array([[table[f"{w}|{c}|interference_removed"][i] for c in sim.INTERFERED]
                               for i in range(len(SEEDS3))])
        lines.append(f"{w:10s} RMSE per seed (geometric mean over six conditions) "
                     f"{np.round(np.exp(np.log(removed[w]).mean(1)), 2)}")
    for pair in (("selective", "rot_sel"), ("decay_sel", "decoupled"), ("selective", "decoupled"),
                 ("decay_sel", "rot_sel")):
        ratio = np.exp(np.log(removed[pair[0]] / removed[pair[1]]).mean(1))
        lines.append(f"{pair[0]} / {pair[1]}: {value_range(ratio)} per seed")
    write_text("rule_exchange.txt", lines)


if __name__ == "__main__":
    main()
