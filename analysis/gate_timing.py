"""When does the gate close, and what does closing early or late cost? (no retraining)

    python -m analysis.gate_timing      -> results/gate_onset.json, gate_timing.json, gate_timing.txt

Onset: the learned step size aligned to the entry of the burst into the pass band (records with an SIR of -10 or
-20 dB, test SNR 12 dB, three seeds), for causal and look-ahead step-size networks.
Edge shift: oracle-gate weights (runs/snr12_oracle0.01_out1) with only the closing edge of the gate moved; the
release edge stays at the end of the burst plus 16 samples, as in training (closing 16 samples before the entry).
"""
import math

import numpy as np

import sim
from common import SEEDS3
from common import device
from common import load_run
from common import mean_sd
from common import md_table
from common import predict
from common import rmse
from common import write_json
from common import write_text

OFFSETS = np.arange(-32, 33)
ONSET_CONDS = ["sir-10_d0.2", "sir-10_d0.5", "sir-20_d0.2", "sir-20_d0.5"]
ONSET_MODELS = [("dec k7", "snr12", "decoupled"), ("dec k23", "snr12_k23", "decoupled"),
                ("dec la16", "snr12_k23_la16", "decoupled"), ("sel k7", "snr12", "selective"),
                ("sel la16", "snr12_k23_la16", "selective")]
CELLS = ["selective", "decay_sel", "rot_sel", "decoupled"]
LEADS = [64, 32, 16, 12, 8, 4, 0, -4, -8, -16]
TRAINED_LEAD = 16
ORACLE_TAG = "snr12_oracle0.01_out1"
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def onset(dev):
    ts = {12: sim.load_or_make_testset("data", 12.0, 2000), 6: sim.load_or_make_testset("data", 6.0, 2000)}
    result = {"offsets": OFFSETS.tolist()}
    say("== learned step size around the entry of the burst (test SNR 12 dB, mean over three seeds)")
    for item in ONSET_MODELS:
        curves = []
        clean = {6: [], 12: []}
        for s in SEEDS3:
            model = load_run(item[1], item[2], s, dev)
            aligned = []
            for c in ONSET_CONDS:
                dt = predict(model, ts[12][f"{c}/x"], dev, batch=500)["dt"]
                burst = ts[12][f"{c}/burst"]
                entry = burst.argmax(1)
                ok = (entry >= 32) & (entry < burst.shape[1] - 32)
                idx = entry[ok, None] + OFFSETS[None, :]
                aligned.append(dt[ok][np.arange(ok.sum())[:, None], idx])
            curves.append(np.concatenate(aligned).mean(0))
            for snr in (6, 12):
                dt = predict(model, ts[snr]["clean/x"], dev, batch=500)["dt"]
                clean[snr].append([dt.mean(), (dt < 0.5).mean()])
        curve = np.mean(curves, 0)
        before = curve[:6].mean()
        inside = curve[-8:].mean()
        closed = {}
        for frac in (0.1, 0.5, 0.9):
            level = before - frac * (before - inside)
            closed[f"{frac:g}"] = int(OFFSETS[np.argmax(curve <= level)])
        c6 = np.mean(clean[6], 0)
        c12 = np.mean(clean[12], 0)
        result[item[0]] = {"curve": curve.tolist(), "before": float(before), "inside": float(inside),
                           "closed": closed}
        say(f"{item[0]}: dt before {before:.3f}, inside {inside:.3f}; 10/50/90 % closed at entry "
            f"{closed['0.1']:+d}/{closed['0.5']:+d}/{closed['0.9']:+d} | records without interference: mean dt "
            f"{c12[0]:.3f} (SNR 12) {c6[0]:.3f} (SNR 6), share below 0.5 {c12[1]:.4f} / {c6[1]:.4f}")
    write_json("gate_onset.json", result)


def gate_from(burst, lead, release=16):
    """Gate from the first burst sample minus lead to the last burst sample plus release."""
    length = burst.shape[1]
    has = burst.any(1)
    first = np.argmax(burst, 1)
    last = length - 1 - np.argmax(burst[:, ::-1], 1)
    idx = np.arange(length)[None, :]
    return (idx >= (first - lead)[:, None]) & (idx <= (last + release)[:, None]) & has[:, None]


def edge_shift(dev):
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    table = {}
    for v in CELLS:
        for s in SEEDS3:
            model = load_run(ORACLE_TAG, v, s, dev)
            for c in sim.INTERFERED:
                for lead in LEADS:
                    gate = gate_from(ts[f"{c}/burst"], lead)
                    pred = predict(model, ts[f"{c}/x"], dev, gate=gate, gate_eps=0.01, gate_out=1.0)["pred"]
                    table.setdefault(f"{v}|{lead}", {}).setdefault(str(s), {})[c] = rmse(pred - ts[f"{c}/R"])
            print(f"{v} seed {s} done", flush=True)
    write_json("gate_timing.json", {"seeds": SEEDS3, "leads": LEADS, "rmse": table})
    say("\n== moving the closing edge of the oracle gate (test SNR 12 dB, three seeds)")
    say("ratio to the trained timing (16 samples before the entry), geometric mean over the six interference "
        "conditions: mean over seeds (range)")
    rows = []
    for lead in LEADS:
        cells = []
        for v in CELLS:
            logs = []
            for s in SEEDS3:
                a = table[f"{v}|{lead}"][str(s)]
                b = table[f"{v}|{TRAINED_LEAD}"][str(s)]
                logs.append(np.mean([math.log(a[c] / b[c]) for c in sim.INTERFERED]))
            logs = np.array(logs)
            cells.append(f"{math.exp(logs.mean()):.2f} ({math.exp(logs.min()):.2f}-{math.exp(logs.max()):.2f})")
        rows.append([f"{lead:+d}"] + cells)
    say(md_table(["lead (samples before the entry)"] + CELLS, rows))
    rows = []
    for lead in LEADS:
        cells = []
        for v in CELLS:
            means = [np.mean([table[f"{v}|{lead}"][str(s)][c] for c in sim.INTERFERED]) for s in SEEDS3]
            cells.append(mean_sd(means))
        rows.append([f"{lead:+d}"] + cells)
    say("\nRMSE (m), mean over the six interference conditions, mean and SD over seeds")
    say(md_table(["lead"] + CELLS, rows))


def main():
    dev = device()
    onset(dev)
    edge_shift(dev)
    write_text("gate_timing.txt", LINES)


if __name__ == "__main__":
    main()
