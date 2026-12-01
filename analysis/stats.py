"""RMSE ratios between models with nominal 95 % t intervals over seeds.

    python -m analysis.stats        -> results/stats.txt

For two models trained with the same seed, the RMSE ratio in each test condition, then the geometric mean over the
conditions. Each line gives the range of this per-seed ratio, its geometric mean over seeds with the interval, and
the number of seed-condition pairs in which the first model had the lower RMSE. Section C reads
results/readout_exclusion.json (python -m analysis.readout_exclusion).
"""
import json
import os

import numpy as np

from common import RESULTS
from common import RUNS
from common import SEEDS3
from common import SEEDS5
from common import ratio_text
from common import run_rmse
from common import seed_log_ratio
from common import summary
from common import write_text
from sim import COND_NAMES

ORACLE = "snr12_oracle0.01_out1"
MIXED = "snrmix0-21_n10000"
EULER = "snr12_euler"
EULER_ORACLE = "snr12_euler_oracle0.01_out1"
PLACEMENTS = ("selective", "rot_sel", "decay_sel", "decoupled")
COUPLINGS = [("rot_sel", "decoupled", "rotation cost, decay fixed"),
             ("selective", "decay_sel", "rotation cost, decay coupled"),
             ("decay_sel", "decoupled", "decay cost, rotation fixed"),
             ("selective", "rot_sel", "decay cost, rotation coupled")]
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def compare(tag_a, var_a, tag_b, var_b, seeds, snr="12", d=2, label=None):
    a = run_rmse(tag_a, var_a, seeds, snr)
    b = run_rmse(tag_b, var_b, seeds, snr)
    lg = seed_log_ratio(a, b)
    name = label or f"{tag_a}:{var_a} / {tag_b}:{var_b}"
    say(f"{name} @SNR{snr}: {ratio_text(lg, d)}; A<B in {(a < b).sum()}/{a.size}")
    return lg


def pooled(tag, variant, seeds, snr="12"):
    """RMSE over all test records of a seed (equal count per condition)."""
    return np.sqrt((run_rmse(tag, variant, seeds, snr) ** 2).mean(1))


def section_a():
    say("== A. 2x2, learned gate, power readout (runs/snr12, 5 seeds)")
    for snr in ("12", "6", "18"):
        compare("snr12", "selective", "snr12", "decoupled", SEEDS5, snr, label="Mamba/decoupled")
    for item in COUPLINGS + [("selective", "lti", "Mamba/LTI"), ("decoupled", "lti", "decoupled/LTI")]:
        compare("snr12", item[0], "snr12", item[1], SEEDS5, label=item[2])
    g1 = seed_log_ratio(run_rmse("snr12", "rot_sel", SEEDS5), run_rmse("snr12", "decoupled", SEEDS5))
    g2 = seed_log_ratio(run_rmse("snr12", "selective", SEEDS5), run_rmse("snr12", "decay_sel", SEEDS5))
    say(f"interaction (rotation cost with coupled decay / with fixed decay): {ratio_text(g2 - g1, 3)}")
    say(f"pooled RMSE (14,000 records) Mamba {np.round(pooled('snr12', 'selective', SEEDS5), 2)}  "
        f"decoupled {np.round(pooled('snr12', 'decoupled', SEEDS5), 2)}")
    for tag in ("snr6", "snr18"):
        for snr in ("6", "12", "18"):
            compare(tag, "selective", tag, "decoupled", SEEDS3, snr, label=f"trained {tag}: Mamba/decoupled")


def section_b():
    say("\n== B. 2x2, oracle binary gate (runs/snr12_oracle0.01_out1, 3 seeds)")
    for item in COUPLINGS + [("selective", "decoupled", "Mamba/decoupled")]:
        compare(ORACLE, item[0], ORACLE, item[1], SEEDS3, label=item[2])
    for item in COUPLINGS[:2]:
        learned = seed_log_ratio(run_rmse("snr12", item[0], SEEDS3), run_rmse("snr12", item[1], SEEDS3))
        oracle = seed_log_ratio(run_rmse(ORACLE, item[0], SEEDS3), run_rmse(ORACLE, item[1], SEEDS3))
        say(f"{item[2]} shrink (learned effect / oracle effect): {ratio_text(learned - oracle, 1)}")
    say("-- oracle gate inside, network outside (runs/snr12_oracle0.01, 3 seeds)")
    compare("snr12_oracle0.01", "selective", "snr12_oracle0.01", "decoupled", SEEDS3,
            label="Mamba/decoupled, oracle inside")
    compare("snr12_oracle0.01", "selective", "snr12", "selective", SEEDS3, label="Mamba oracle-inside / Mamba learned")
    learned = seed_log_ratio(run_rmse("snr12", "selective", SEEDS3), run_rmse("snr12", "decoupled", SEEDS3))
    inside = seed_log_ratio(run_rmse("snr12_oracle0.01", "selective", SEEDS3),
                            run_rmse("snr12_oracle0.01", "decoupled", SEEDS3))
    say(f"share of the log gap removed by the oracle-inside gate: {np.round(1 - inside / learned, 2)}")


def section_c():
    say("\n== C. gate-excluded readout (results/readout_exclusion.json, 6 interference conditions, 3 seeds)")
    path = os.path.join(RESULTS, "readout_exclusion.json")
    if not os.path.exists(path):
        say("run python -m analysis.readout_exclusion first")
        return
    with open(path, encoding="utf-8") as f:
        ex = json.load(f)
    for pair in (("decay_sel", "decoupled"), ("selective", "rot_sel")):
        full = seed_log_ratio(np.array(ex[pair[0]]["full"]), np.array(ex[pair[1]]["full"]))
        excl = seed_log_ratio(np.array(ex[pair[0]]["excl"]), np.array(ex[pair[1]]["excl"]))
        say(f"{pair[0]}/{pair[1]}: full {ratio_text(full)} -> gate excluded {ratio_text(excl)}; "
            f"change {ratio_text(excl - full)}; share of log gap left {np.round(excl / full, 2)}")


def section_d():
    say("\n== D. input-dependent B_n (runs/snr12_selb, 3 seeds)")
    compare("snr12_selb", "selective", "snr12", "selective", SEEDS3, label="Mamba+B / Mamba")
    compare("snr12_selb", "selective", "snr12", "lti", SEEDS3, label="Mamba+B / LTI")
    compare("snr12_selb", "selective", "snr12", "decoupled", SEEDS3, label="Mamba+B / decoupled")
    compare("snr12_selb", "selective", "snr12_selb", "decoupled", SEEDS3, label="Mamba+B / decoupled+B")
    compare("snr12_selb", "decoupled", "snr12", "decoupled", SEEDS3, label="decoupled+B / decoupled")


def section_e():
    say("\n== E. final-state readout (runs/*_last, 3 seeds)")
    for pair in ((ORACLE, ORACLE + "_last"), ("snr12", "snr12_last")):
        power_tag = pair[0]
        last_tag = pair[1]
        for item in COUPLINGS:
            lp = seed_log_ratio(run_rmse(power_tag, item[0], SEEDS3), run_rmse(power_tag, item[1], SEEDS3))
            ll = seed_log_ratio(run_rmse(last_tag, item[0], SEEDS3), run_rmse(last_tag, item[1], SEEDS3))
            say(f"{last_tag} {item[0]}/{item[1]}: power {ratio_text(lp)} | last {ratio_text(ll)} | "
                f"last/power {ratio_text(ll - lp, 3)}")
        for v in ("decoupled", "decay_sel", "selective", "rot_sel"):
            gp = np.exp(np.log(run_rmse(power_tag, v, SEEDS3)).mean(1)).mean()
            gl = np.exp(np.log(run_rmse(last_tag, v, SEEDS3)).mean(1)).mean()
            say(f"  {last_tag} {v}: geo RMSE power {gp:.2f} m -> last {gl:.2f} m (seeds 3)")


def section_f():
    say("\n== F. look-ahead and baselines (3 seeds)")
    for snr in ("12", "6", "18"):
        compare("snr12_k23_la16", "decoupled", "snr12_k23", "decoupled", SEEDS3, snr,
                label="look-ahead / same-width causal")
        compare("snr12_k23", "decoupled", "snr12", "decoupled", SEEDS3, snr, label="k23 causal / k7")
        compare("snr12_k23_la16", "decoupled", "snr12", "decoupled", SEEDS3, snr, label="look-ahead / k7")
    for model in ("cnn", "gru", "tfm", "resnet", "mlp"):
        for snr in ("12", "6", "18"):
            compare("snr12", model, "snr12", "decoupled", SEEDS3, snr, label=f"{model} / decoupled k7")
        compare("snr12", model, "snr12_k23_la16", "decoupled", SEEDS3, label=f"{model} / look-ahead")
        compare("snr12", "selective", "snr12", model, SEEDS3, label=f"Mamba / {model}")
    for item in (("snr12", "decoupled"), ("snr12_k23_la16", "decoupled"), ("snr12", "resnet"), ("snr12", "gru")):
        say(f"pooled RMSE {item[0]}:{item[1]} {np.round(pooled(item[0], item[1], SEEDS3), 2)}; per-condition seed "
            f"mean {np.round(run_rmse(item[0], item[1], SEEDS3).mean(0), 2)}")


def section_g():
    say("\n== G. classical references at SNR 12 (2000 records per condition)")
    cl = np.load(os.path.join(RUNS, "classic", "classic_snr12_n2000.npz"))
    per = {}
    for key in ("mask_ls", "mask_ls_tuned", "blank_fft512_interp", "fft512_interp", "blank_fft512"):
        per[key] = np.array([np.sqrt(np.mean((cl[f"{c}/{key}"] - cl[f"{c}/R"]) ** 2)) for c in COND_NAMES])
    say(f"masked LS, default detector (Table I) per condition {np.round(per['mask_ls'], 2)}")
    for key in ("mask_ls_tuned", "blank_fft512_interp", "fft512_interp", "blank_fft512"):
        e = per[key]
        say(f"{key}: per condition {np.round(e, 2)}; pooled {np.sqrt((e ** 2).mean()):.2f} m")
    for item in (("snr12_k23_la16", "decoupled", "look-ahead"), ("snr12", "decoupled", "decoupled k7")):
        m = run_rmse(item[0], item[1], SEEDS3)
        default = per["mask_ls"]
        tuned = per["mask_ls_tuned"]
        fft = per["blank_fft512_interp"]
        say(f"{item[2]} / masked LS default: per-condition seed-mean ratio {np.round(m.mean(0) / default, 1)}; "
            f"per-seed geo {ratio_text(np.log(m / default).mean(1))}")
        say(f"{item[2]} / masked LS tuned: per-condition seed-mean ratio {np.round(m.mean(0) / tuned, 1)}; "
            f"per-seed geo {ratio_text(np.log(m / tuned).mean(1))}")
        say(f"blank+interp FFT / {item[2]}: per-seed geo {ratio_text(np.log(fft / m).mean(1))}; pooled FFT "
            f"{np.sqrt((fft ** 2).mean()):.2f} vs {item[2]} {np.round(pooled(item[0], item[1], SEEDS3), 2)}")


def section_h():
    say("\n== H. Mamba-3-inspired (runs/snr12_m3, 3 seeds)")
    for pair in (("m3_sel", "m3_dec"), ("m3_selS", "m3_decS"), ("m3_selA", "m3_decA")):
        for snr in ("12", "6", "18"):
            compare("snr12_m3", pair[0], "snr12_m3", pair[1], SEEDS3, snr)
    compare("snr12_m3", "m3_sel", "snr12", "decay_sel", SEEDS3)
    for v in ("m3_selS", "m3_selA", "m3_decS"):
        compare("snr12_m3", v, "snr12", "decoupled", SEEDS3)


def section_i():
    say("\n== I. mixed-SNR training (runs/snrmix0-21_n10000*, 0 to 21 dB in equal shares, "
        "10,000 records/epoch, 3 seeds)")
    for snr in [str(x) for x in range(0, 22, 3)]:
        compare(MIXED, "selective", MIXED, "decoupled", SEEDS3, snr, label="mixed (eight test SNRs): Mamba/decoupled")
    for snr in ("0", "6", "12", "18", "21"):
        compare(MIXED, "selective", MIXED, "decoupled", SEEDS3, snr, label="mixed: Mamba/decoupled")
    for snr in ("0", "6", "12", "18"):
        compare(MIXED + "_k23_la16", "decoupled", MIXED + "_k23", "decoupled", SEEDS3, snr,
                label="mixed: look-ahead / same-width causal")
        compare(MIXED + "_k23", "decoupled", MIXED, "decoupled", SEEDS3, snr, label="mixed: k23 causal / k7")
        compare(MIXED + "_k23_la16", "decoupled", MIXED, "decoupled", SEEDS3, snr, label="mixed: look-ahead / k7")
    for model in ("resnet", "gru", "tfm", "cnn", "mlp256"):
        for snr in ("0", "6", "12", "18"):
            compare(MIXED, model, MIXED, "decoupled", SEEDS3, snr, label=f"mixed: {model} / decoupled k7")
        compare(MIXED, model, MIXED + "_k23_la16", "decoupled", SEEDS3, label=f"mixed: {model} / look-ahead")
    pairs = [(MIXED, "snr12", "decoupled"), (MIXED, "snr12", "selective"),
             (MIXED + "_k23_la16", "snr12_k23_la16", "decoupled"), (MIXED + "_k23", "snr12_k23", "decoupled"),
             (MIXED, "snr12", "resnet")]
    for item in pairs:
        for snr in ("6", "12", "18"):
            compare(item[0], item[2], item[1], item[2], SEEDS3, snr, label=f"mixed / SNR12-trained {item[0]}:{item[2]}")
    for item in ((MIXED, "decoupled"), (MIXED, "selective"), (MIXED + "_k23_la16", "decoupled"),
                 (MIXED + "_k23", "decoupled"), (MIXED, "resnet"), (MIXED, "gru")):
        say(f"pooled RMSE @12 {item[0]}:{item[1]} {np.round(pooled(item[0], item[1], SEEDS3), 2)}")
    for item in ((MIXED, "decoupled"), (MIXED + "_k23", "decoupled")):
        epochs = [summary(item[0], item[1], s).get("epochs_run") for s in SEEDS3]
        say(f"epochs run {item[0]}:{item[1]} {epochs}")


def section_j():
    say("\n== J. Euler injection Delta_n B x[n] (runs/snr12_euler 5 seeds, runs/snr12_euler_oracle0.01_out1 3 seeds)")
    for group in (("snr12", EULER, SEEDS5, "learned"), (ORACLE, EULER_ORACLE, SEEDS3, "oracle")):
        zoh = group[0]
        euler = group[1]
        seeds = group[2]
        name = group[3]
        for v in PLACEMENTS:
            compare(euler, v, zoh, v, seeds, label=f"{name}: Euler/ZOH {v}")
        for item in [("selective", "decoupled", "Mamba/decoupled")] + COUPLINGS:
            le = compare(euler, item[0], euler, item[1], seeds, label=f"{name} Euler: {item[2]}")
            lz = seed_log_ratio(run_rmse(zoh, item[0], seeds), run_rmse(zoh, item[1], seeds))
            say(f"   change Euler/ZOH: {ratio_text(le - lz)}")
        g1 = seed_log_ratio(run_rmse(euler, "rot_sel", seeds), run_rmse(euler, "decoupled", seeds))
        g2 = seed_log_ratio(run_rmse(euler, "selective", seeds), run_rmse(euler, "decay_sel", seeds))
        say(f"{name} Euler interaction: {ratio_text(g2 - g1, 3)}")
    for snr in ("6", "18"):
        compare(EULER, "selective", EULER, "decoupled", SEEDS5, snr, label="learned Euler: Mamba/decoupled")
    compare(EULER, "selective", "snr12", "lti", SEEDS5, label="learned Euler Mamba / LTI (ZOH run; LTI has Delta = 1)")
    compare(EULER, "decoupled", "snr12", "lti", SEEDS5, label="learned Euler decoupled / LTI")
    say(f"pooled RMSE Euler Mamba {np.round(pooled(EULER, 'selective', SEEDS5), 2)}  "
        f"decoupled {np.round(pooled(EULER, 'decoupled', SEEDS5), 2)}")


def section_k():
    say("\n== K. readout change per cell, Mamba/decoupled under the final-state readout, mixed vs fixed look-ahead")
    for pair in (("snr12", "snr12_last"), (ORACLE, ORACLE + "_last")):
        for v in PLACEMENTS:
            lg = seed_log_ratio(run_rmse(pair[1], v, SEEDS3), run_rmse(pair[0], v, SEEDS3))
            say(f"{pair[1]} {v} last/power (same seed): {ratio_text(lg)}")
        compare(pair[1], "selective", pair[1], "decoupled", SEEDS3, label=f"{pair[1]} Mamba/decoupled")
    compare("snr12", "selective", "snr12", "decoupled", SEEDS3, label="snr12 Mamba/decoupled on the three seeds")
    fixed = seed_log_ratio(run_rmse("snr12_k23_la16", "decoupled", SEEDS3), run_rmse("snr12_k23", "decoupled", SEEDS3))
    mixed = seed_log_ratio(run_rmse(MIXED + "_k23_la16", "decoupled", SEEDS3),
                           run_rmse(MIXED + "_k23", "decoupled", SEEDS3))
    say(f"same-width look-ahead effect per seed: fixed {np.round(np.exp(fixed), 3)} "
        f"mixed {np.round(np.exp(mixed), 3)}; "
        f"mixed/fixed {ratio_text(mixed - fixed)}")
    per_snr = []
    for snr in ("0", "3", "6", "9", "12", "15", "18", "21"):
        lg = seed_log_ratio(run_rmse(MIXED + "_k23_la16", "decoupled", SEEDS3, snr),
                            run_rmse(MIXED, "decoupled", SEEDS3, snr))
        per_snr.append(np.exp(lg))
    per_snr = np.array(per_snr)
    say(f"mixed look-ahead / k7 over all eight test SNRs (0-21 dB): {per_snr.min():.3f}-{per_snr.max():.3f} per seed")


def section_l():
    say("\n== L. training at 6 dB with the look-ahead step-size network (3 seeds, mean RMSE per condition)")
    models = [("dec k7, train 6", "snr6", "decoupled"), ("dec k23, train 6", "snr6_k23", "decoupled"),
              ("dec la16, train 6", "snr6_k23_la16", "decoupled"), ("dec k7, train 12", "snr12", "decoupled"),
              ("dec k23, train 12", "snr12_k23", "decoupled"), ("dec la16, train 12", "snr12_k23_la16", "decoupled")]
    for snr in ("6", "12", "18"):
        rm = [run_rmse(m[1], m[2], SEEDS3, snr) for m in models]
        say(f"--- test SNR {snr} dB")
        for i in range(len(models)):
            say(f"  {models[i][0]:20s} " + " ".join(f"{x:6.2f}" for x in rm[i].mean(0)))
        for pair in ((2, 1), (1, 0), (2, 0), (5, 4), (2, 5), (0, 3)):
            a = rm[pair[0]]
            b = rm[pair[1]]
            say(f"  {models[pair[0]][0]} / {models[pair[1]][0]}: {ratio_text(seed_log_ratio(a, b))}; "
                f"A<B in {(a < b).sum()}/{a.size}")


def main():
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()
    section_f()
    section_g()
    section_h()
    section_i()
    section_j()
    section_k()
    section_l()
    write_text("stats.txt", LINES)


if __name__ == "__main__":
    main()
