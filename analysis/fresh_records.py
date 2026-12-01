"""The main comparisons repeated on fresh test records with new seeds (no retraining).

    python -m analysis.fresh_records      -> results/fresh_records.txt

Same generator as the standard test records, seeds test_seed + 900000, 2000 records per condition, SNR 12 dB.
"""
import os

import numpy as np

import sim
from common import SEEDS3
from common import SEEDS5
from common import device
from common import load_args
from common import load_run
from common import oracle_kwargs
from common import predict
from common import ratio_text
from common import rmse
from common import run_dir
from common import write_text

ORACLE = "snr12_oracle0.01_out1"
OFFSET = 900_000
PAIRS = [("Mamba/decoupled", "snr12", "selective", "snr12", "decoupled", SEEDS5),
         ("Mamba/LTI", "snr12", "selective", "snr12", "lti", SEEDS5),
         ("decoupled/LTI", "snr12", "decoupled", "snr12", "lti", SEEDS5),
         ("learned rot-sel/decoupled", "snr12", "rot_sel", "snr12", "decoupled", SEEDS5),
         ("learned Mamba/decay-sel", "snr12", "selective", "snr12", "decay_sel", SEEDS5),
         ("learned decay-sel/decoupled", "snr12", "decay_sel", "snr12", "decoupled", SEEDS5),
         ("learned Mamba/rot-sel", "snr12", "selective", "snr12", "rot_sel", SEEDS5),
         ("oracle rot-sel/decoupled", ORACLE, "rot_sel", ORACLE, "decoupled", SEEDS3),
         ("oracle Mamba/decay-sel", ORACLE, "selective", ORACLE, "decay_sel", SEEDS3),
         ("oracle decay-sel/decoupled", ORACLE, "decay_sel", ORACLE, "decoupled", SEEDS3),
         ("oracle Mamba/rot-sel", ORACLE, "selective", ORACLE, "rot_sel", SEEDS3),
         ("look-ahead/same-width causal", "snr12_k23_la16", "decoupled", "snr12_k23", "decoupled", SEEDS3),
         ("same-width causal/k7", "snr12_k23", "decoupled", "snr12", "decoupled", SEEDS3),
         ("Mamba look-ahead/Mamba k7", "snr12_k23_la16", "selective", "snr12", "selective", SEEDS3),
         ("CNN/decoupled", "snr12", "cnn", "snr12", "decoupled", SEEDS3),
         ("GRU/decoupled", "snr12", "gru", "snr12", "decoupled", SEEDS3),
         ("Transformer/decoupled", "snr12", "tfm", "snr12", "decoupled", SEEDS3),
         ("m3_sel/m3_dec", "snr12_m3", "m3_sel", "snr12_m3", "m3_dec", SEEDS3),
         ("m3_sel/decay-sel", "snr12_m3", "m3_sel", "snr12", "decay_sel", SEEDS3),
         ("m3_selA/m3_decA", "snr12_m3", "m3_selA", "snr12_m3", "m3_decA", SEEDS3),
         ("m3_selS/m3_decS", "snr12_m3", "m3_selS", "snr12_m3", "m3_decS", SEEDS3),
         ("m3_selA/decoupled", "snr12_m3", "m3_selA", "snr12", "decoupled", SEEDS3)]


def fresh_testset(snr=12.0, n=2000):
    path = os.path.join("data", f"test_fresh_snr{snr:g}_n{n}.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    out = {}
    for index in range(len(sim.CONDITIONS)):
        cond = sim.CONDITIONS[index]
        rng = np.random.default_rng(sim.test_seed(snr, index) + OFFSET)
        if cond["sir"] is None:
            d = sim.generate(rng, n, snr, p_interf=0.0)
        else:
            d = sim.generate(rng, n, snr, sir_db=cond["sir"], duty=cond["duty"], p_interf=1.0)
        for key in ("x", "x_clean", "R", "burst"):
            out[f"{cond['name']}/{key}"] = d[key]
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def evaluate(ts, tag, variant, seeds, dev, cache):
    """RMSE [seed, condition] of one model group on one test set, cached by (tag, variant, seeds)."""
    key = (tag, variant, tuple(seeds))
    if key not in cache:
        rows = []
        for s in seeds:
            model = load_run(tag, variant, s, dev)
            args = load_args(os.path.join(run_dir(tag, variant, s), "ckpt.pt"))
            row = []
            for c in sim.COND_NAMES:
                pred = predict(model, ts[f"{c}/x"], dev, **oracle_kwargs(args, ts[f"{c}/burst"]))["pred"]
                row.append(rmse(pred - ts[f"{c}/R"]))
            rows.append(row)
        cache[key] = np.array(rows)
    return cache[key]


def main():
    dev = device()
    sets = {"standard": sim.load_or_make_testset("data", 12.0, 2000), "fresh": fresh_testset()}
    caches = {"standard": {}, "fresh": {}}
    lines = ["# Main comparisons on the standard and on fresh test records (SNR 12 dB)", ""]
    for pair in PAIRS:
        parts = []
        for name in ("standard", "fresh"):
            a = evaluate(sets[name], pair[1], pair[2], pair[5], dev, caches[name])
            b = evaluate(sets[name], pair[3], pair[4], pair[5], dev, caches[name])
            parts.append(f"{name}: {ratio_text(np.log(a / b).mean(1))}, A<B in {(a < b).sum()}/{a.size}")
        lines.append(f"{pair[0]:32s} " + " | ".join(parts))
        print(lines[-1], flush=True)
    write_text("fresh_records.txt", lines)


if __name__ == "__main__":
    main()
