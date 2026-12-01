"""Figures of the paper, drawn from the saved runs and the result files.

    python -m figures.make_figures                 all figures -> figures/*.pdf and *.png
    python -m figures.make_figures 2x2 timing      some of them

    system    signal chain and estimator (block diagram)
    poles     path of the pole of one mode as the gate closes
    2x2       RMSE of the four placements with the learned and the oracle gate     (runs)
    barrier   gate direction during training                                    (results/gate_direction.json)
    readout   time-averaged power against final-state readout                   (runs)
    snr_sir   RMSE against SNR and SIR                                          (results/sweep.json)
    timing    gate onset and the cost of moving the closing edge     (results/gate_onset.json, gate_timing.json)
    mixed     all learned models after mixed-SNR training                        (runs, runs/classic)
    sparc     SPARC-inspired update and its ablations                            (runs)

Color is the rotation (orange coupled to the step size, blue fixed); the marker is the decay (filled circle
coupled, open square fixed).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patches import FancyBboxPatch

from common import RESULTS
from common import RUNS
from common import SEEDS3
from common import SEEDS5
from common import run_rmse
from sim import COND_NAMES

OUT = os.path.dirname(os.path.abspath(__file__))
XLAB = ["none", "0/0.2", "0/0.5", "−10/0.2", "−10/0.5", "−20/0.2", "−20/0.5"]
PLACEMENTS = ["selective", "rot_sel", "decay_sel", "decoupled"]
ORANGE = "#eb6834"
BLUE = "#2a78d6"
INK = "#52514e"
GRID = "#e4e3df"
STYLE = {"selective": {"color": ORANGE, "marker": "o", "mfc": ORANGE},
         "rot_sel": {"color": ORANGE, "marker": "s", "mfc": "white"},
         "decay_sel": {"color": BLUE, "marker": "o", "mfc": BLUE},
         "decoupled": {"color": BLUE, "marker": "s", "mfc": "white"}}
NAME = {"selective": r"Mamba-style $(-\alpha+j\omega)\Delta$", "rot_sel": r"rotation-only $-\alpha+j\omega\Delta$",
        "decay_sel": r"decay-only $-\alpha\Delta+j\omega$", "decoupled": r"decoupled $-\alpha+j\omega$"}
SHORT = {"selective": "Mamba-style", "rot_sel": "rotation-only", "decay_sel": "decay-only", "decoupled": "decoupled"}
SNRS = [0, 3, 6, 9, 12, 15, 18, 21]
SIRS = [-21, -18, -15, -12, -9, -6, -3, 0, 3, 6, 9, 12, 15, 18, 21]
LOWS = [-24, -21, -18, -15, -12, -9, -6, -3]
MIXED = "snrmix0-21_n10000"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_{name}.{ext}"), dpi=300)
    plt.close(fig)


def clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def plain_log_ticks(axis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, pos: f"{v:g}"))


def load_json(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def geo_over_conditions(tag, variant, seeds, snr="12"):
    """Per seed, the geometric mean of the RMSE over the seven conditions."""
    return np.exp(np.log(run_rmse(tag, variant, seeds, snr)).mean(1))


def fig_system():
    fig = plt.figure(figsize=(7.16, 2.5))
    ax = fig.add_subplot()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34.5)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)

    def box(x, y, w, h, text, fc="#f4f3ef", ec=INK, fs=7.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#0b0b0b", linespacing=1.15)

    def arrow(x0, y0, x1, y1, text=None, dy=1.0, color=INK, fs=7.4):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": color, "shrinkA": 0, "shrinkB": 0,
                                "mutation_scale": 7})
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=fs, color=color)

    top = 24.0
    height = 7.0
    ax.text(0.5, 34.2, "Signal chain (simulated)", fontsize=8, color=INK, va="top", fontweight="bold")
    box(0.5, top, 15, height, "target beat tone\n$a\\cos(2\\pi f_b t+\\phi)$\n+ interfering chirp")
    box(20, top, 12, height, "white noise\nadded")
    box(36.5, top, 15, height, "low-pass FIR\n129 taps, 120 kHz")
    box(56, top, 13.5, height, "decimate by 2\n$f_s=512$ kHz")
    box(74, top, 25.5, height, "record $x[n]$, $N=512$ real samples:\ntone + burst $i[n]$ + noise $w[n]$", fc="#ffffff")
    for edges in ((15.5, 20), (32, 36.5), (51.5, 56), (69.5, 74)):
        arrow(edges[0], top + height / 2, edges[1], top + height / 2)
    bottom = 3.2
    bh = 11.8
    ax.text(8.0, 18.2, "Estimator (one layer)", fontsize=8, color=INK, va="bottom", fontweight="bold")
    box(0.5, bottom, 11, bh, "RMS\nnormal-\nization\n$\\tilde x[n]$")
    box(14.5, bottom, 17.5, bh, "step-size network:\nconvolution\n(kernel 7, 16 ch.),\nSiLU, linear, softplus",
        fc="#fdeee7", ec=ORANGE)
    box(35, bottom, 30, bh, "32 complex modes $A_k=-\\alpha_k+j\\omega_k$\n"
        "$h_k[n]=e^{s_{k,n}}h_k[n-1]+u_{k,n}$\n"
        "injection $u_{k,n}$: gated by $\\Delta_n$ (all)\n"
        "pole $e^{s_{k,n}}$: $\\Delta_n$ scales the decay,\nthe rotation, both, or neither",
        fc="#eaf1fb", ec=BLUE, fs=7.6)
    box(68.5, bottom, 15.5, bh, "readout $p_k$\ntime-averaged power\nor final state")
    box(87.5, bottom, 12, bh, "LayerNorm\nMLP $\\to\\hat R$")
    ax.plot([86.75, 86.75, 6.0, 6.0], [top - 0.4, 21.6, 21.6, bottom + bh + 1.6], color=INK, lw=0.7)
    arrow(6.0, bottom + bh + 1.6, 6.0, bottom + bh + 0.35)
    arrow(11.5, bottom + bh / 2, 14.5, bottom + bh / 2)
    arrow(32, bottom + bh / 2, 35, bottom + bh / 2, r"$\Delta_n$", dy=0.6, color=ORANGE)
    ax.plot([6.0, 6.0, 40.0], [bottom - 0.35, 1.0, 1.0], color=INK, lw=0.6)
    arrow(40.0, 1.0, 40.0, bottom - 0.35)
    ax.text(23, 1.4, r"$\tilde x[n]$", fontsize=6.3, color=INK, ha="center", va="bottom")
    arrow(65, bottom + bh / 2, 68.5, bottom + bh / 2, r"$h_k[n]$", dy=0.6)
    arrow(84, bottom + bh / 2, 87.5, bottom + bh / 2)
    save(fig, "system")


def fig_poles():
    alpha = 0.35
    omega = 1.15
    d = np.linspace(1.0, 0.0, 200)
    paths = {"selective": np.exp((-alpha + 1j * omega) * d),
             "rot_sel": np.exp(-alpha + 1j * omega * d),
             "decay_sel": np.exp(-alpha * d + 1j * omega),
             "decoupled": np.exp(-alpha + 1j * omega) * np.ones_like(d)}
    fig = plt.figure(figsize=(3.45, 1.12))
    axes = fig.subplots(1, 4)
    th = np.linspace(0, np.pi / 2 + 0.25, 200)
    for i in range(len(PLACEMENTS)):
        v = PLACEMENTS[i]
        ax = axes[i]
        st = STYLE[v]
        z = paths[v]
        ax.plot(np.cos(th), np.sin(th), color="#8a8984", lw=0.6, ls=(0, (3, 2)))
        ax.plot([0, 1.08], [0, 0], color="#c9c8c3", lw=0.5)
        ax.plot([0, 0], [0, 1.08], color="#c9c8c3", lw=0.5)
        if v != "decoupled":
            ax.plot(z.real, z.imag, color=st["color"], lw=1.2)
            ax.annotate("", xy=(z[126].real, z[126].imag), xytext=(z[120].real, z[120].imag),
                        arrowprops={"arrowstyle": "-|>", "color": st["color"], "lw": 0.8, "mutation_scale": 7})
        ax.plot(z[0].real, z[0].imag, marker=st["marker"], ms=4.2, mec=st["color"], mfc=st["mfc"], mew=0.9, ls="none")
        ax.plot(z[-1].real, z[-1].imag, marker="o", ms=3.4, mec=st["color"], mfc="white", mew=0.9, ls="none")
        ax.set_xlim(-0.08, 1.12)
        ax.set_ylim(-0.08, 1.12)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(SHORT[v], fontsize=7, pad=1, color=st["color"])
    axes[0].text(1.0, -0.05, "1", fontsize=6, ha="center", va="top", color=INK)
    axes[0].text(-0.04, 1.0, "$j$", fontsize=6, ha="right", va="center", color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.84, wspace=0.12)
    save(fig, "poles")


def fig_2x2():
    fig = plt.figure(figsize=(3.45, 3.1))
    axes = fig.subplots(2, 1, sharex=True)
    panels = [{"tag": "snr12", "seeds": SEEDS5, "title": "(a) learned gate"},
              {"tag": "snr12_oracle0.01_out1", "seeds": SEEDS3,
               "title": "(b) oracle gate, the same for all four placements"}]
    offsets = np.array([-0.24, -0.08, 0.08, 0.24])
    for p in range(2):
        ax = axes[p]
        for k in range(len(PLACEMENTS)):
            v = PLACEMENTS[k]
            r = run_rmse(panels[p]["tag"], v, panels[p]["seeds"])
            x = np.arange(len(COND_NAMES)) + offsets[k]
            st = STYLE[v]
            ax.errorbar(x, r.mean(0), yerr=r.std(0, ddof=1), fmt="none", ecolor=st["color"], elinewidth=0.6,
                        capsize=0)
            ax.plot(x, r.mean(0), ls="none", marker=st["marker"], ms=4.2, mec=st["color"], mfc=st["mfc"], mew=0.9,
                    label=NAME[v])
        ax.set_yscale("log")
        ax.set_ylim(0.5, 400)
        ax.grid(axis="y", color=GRID, lw=0.5, which="major")
        ax.set_title(panels[p]["title"], fontsize=8, loc="left", pad=3)
        ax.set_ylabel("RMSE (m)")
        clean_axes(ax)
    axes[1].set_xticks(range(len(COND_NAMES)))
    axes[1].set_xticklabels(XLAB)
    axes[1].set_xlabel("interference: SIR (dB) / duty")
    legend = axes[0].get_legend_handles_labels()
    fig.legend(legend[0], legend[1], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.54, 1.0),
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.6)
    save(fig, "2x2")


def fig_barrier():
    g = load_json("gate_direction.json")
    fig = plt.figure(figsize=(3.45, 1.75))
    axes = fig.subplots(1, 2)
    for v in ["decoupled", "decay_sel", "rot_sel", "selective"]:
        epochs = sorted((k for k in g[v] if k.isdigit()), key=int)
        e = np.array([int(k) for k in epochs])
        ratio = np.array([np.exp(np.mean([np.log(g[v][k][s]["ratio"]["0.5"]) for s in g[v][k]])) for k in epochs])
        dt = np.array([np.exp(np.mean([np.log(g[v][k][s]["dt_in_mean"]) for s in g[v][k]])) for k in epochs])
        st = STYLE[v]
        small = v == "selective"
        for item in ((axes[0], ratio), (axes[1], dt)):
            item[0].plot(np.log1p(e), item[1], color=st["color"], lw=0.8 if small else 1.0, marker=st["marker"],
                         ms=2.4 if small else 4.0, mec=st["color"], mfc=st["mfc"], mew=0.8, label=NAME[v])
    labels = (r"$L(0.5)\,/\,L$", r"learned in-burst $\Delta$")
    limits = ((0.15, 5), (0.08, 1.6))
    ticks = ([0.2, 0.5, 1, 2, 5], [0.1, 0.2, 0.5, 1])
    for i in range(2):
        ax = axes[i]
        ax.set_yscale("log")
        ax.set_ylim(limits[i][0], limits[i][1])
        ax.set_yticks(ticks[i])
        plain_log_ticks(ax.yaxis)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        epoch_ticks = [0, 1, 3, 10, 30]
        ax.set_xticks(np.log1p(epoch_ticks))
        ax.set_xticklabels([str(t) for t in epoch_ticks])
        ax.set_xlabel("epoch")
        ax.set_ylabel(labels[i])
        ax.grid(axis="y", color=GRID, lw=0.5)
        clean_axes(ax)
    axes[0].axhline(1.0, color=INK, lw=0.6, ls=(0, (3, 2)))
    axes[0].text(np.log1p(30), 1.08, "closing hurts", ha="right", va="bottom", fontsize=6.5, color=INK)
    axes[0].text(np.log1p(30), 0.92, "closing helps", ha="right", va="top", fontsize=6.5, color=INK)
    axes[0].set_title("(a)", fontsize=8, loc="left", pad=2)
    axes[1].set_title("(b)", fontsize=8, loc="left", pad=2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "barrier")


def fig_readout():
    panels = [("snr12", "snr12_last", "learned gate"),
              ("snr12_oracle0.01_out1", "snr12_oracle0.01_out1_last", "oracle gate")]
    fig = plt.figure(figsize=(3.45, 1.85))
    axes = fig.subplots(1, 2, sharey=True)
    for p in range(2):
        ax = axes[p]
        for i in range(len(PLACEMENTS)):
            v = PLACEMENTS[i]
            power = float(geo_over_conditions(panels[p][0], v, SEEDS3).mean())
            last = float(geo_over_conditions(panels[p][1], v, SEEDS3).mean())
            st = STYLE[v]
            y = len(PLACEMENTS) - 1 - i
            ax.plot([power, last], [y, y], color=st["color"], lw=1.0, alpha=0.6)
            ax.plot(power, y, marker=st["marker"], ms=4.6, mec=st["color"], mfc=st["color"], mew=0.9, ls="none")
            ax.plot(last, y, marker=st["marker"], ms=4.6, mec=st["color"], mfc="white", mew=0.9, ls="none")
        ax.set_xscale("log")
        ax.set_xlim(1, 70)
        ax.set_xticks([1, 2, 5, 10, 20, 50])
        plain_log_ticks(ax.xaxis)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_title(f"({'ab'[p]}) {panels[p][2]}", fontsize=8, loc="left", pad=3)
        ax.set_xlabel("RMSE (m)")
        ax.set_ylim(-0.6, len(PLACEMENTS) - 0.4)
        clean_axes(ax)
    axes[0].set_yticks(range(len(PLACEMENTS)))
    axes[0].set_yticklabels([SHORT[v] for v in reversed(PLACEMENTS)])
    power_mark = plt.Line2D([], [], marker="o", ls="none", mec=INK, mfc=INK, ms=4.2, label="time-averaged power")
    last_mark = plt.Line2D([], [], marker="o", ls="none", mec=INK, mfc="white", ms=4.2, label="final state")
    fig.legend(handles=[power_mark, last_mark], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.6, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    save(fig, "readout")


def fig_snr_sir():
    res = load_json("sweep.json")

    def ssm(name, v):
        return float(np.mean([res[name]["ssm"][k] for k in res[name]["ssm"] if k.startswith(f"snr12/{v}/")]))

    def series(names, key):
        if key.startswith("ssm:"):
            return np.array([ssm(n, key[4:]) for n in names])
        return np.array([res[n]["classic"][key] for n in names])

    lines = [("crlb", "CRB", {"color": "#0b0b0b", "lw": 0.9, "ls": "-"}),
             ("mask_ls", "blanking + LS", {"color": "#0b0b0b", "lw": 0.9, "ls": (0, (4, 2)), "marker": "^", "ms": 3,
                                          "mfc": "white"}),
             ("ls", "LS, no blanking", {"color": "#8a8984", "lw": 0.9, "ls": (0, (1, 1.5)), "marker": "v", "ms": 3,
                                        "mfc": "white"}),
             ("blank_fft_interp", "blanking + interpolated FFT", {"color": "#8a8984", "lw": 0.9,
                                                                   "ls": (0, (5, 1, 1, 1)), "marker": "x", "ms": 3}),
             ("ssm:decay_sel", "decay-only SSM", {"color": BLUE, "lw": 1.0, "marker": "o", "ms": 3}),
             ("ssm:decoupled", "decoupled SSM", {"color": BLUE, "lw": 1.0, "marker": "s", "ms": 3, "mfc": "white"}),
             ("ssm:selective", "Mamba-style SSM", {"color": ORANGE, "lw": 1.0, "marker": "o", "ms": 3})]
    panels = [([f"low/{s}/clean" for s in LOWS] + [f"snr/{s}/clean" for s in SNRS], LOWS + SNRS, "SNR (dB)",
               "(a) no interference"),
              ([f"snr/{s}/sir-10_d0.5" for s in SNRS], SNRS, "SNR (dB)", "(b) SIR $-10$ dB, duty 0.5"),
              ([f"sir/{s}/d0.5" for s in SIRS], SIRS, "SIR (dB)", "(c) SNR 12 dB, duty 0.5")]
    fig = plt.figure(figsize=(7.16, 2.15))
    axes = fig.subplots(1, 3, sharey=True)
    for p in range(3):
        ax = axes[p]
        panel = panels[p]
        for line in lines:
            if line[0] == "mask_ls" and p == 0:
                continue
            ax.plot(panel[1], series(panel[0], line[0]), label=line[1], **line[2])
        ax.set_yscale("log")
        ax.set_ylim(0.02, 600)
        ax.set_xlabel(panel[2])
        ax.set_title(panel[3], fontsize=8, loc="left", pad=3)
        ax.grid(axis="y", color=GRID, lw=0.5)
        clean_axes(ax)
        plain_log_ticks(ax.yaxis)
    axes[0].set_ylabel("RMSE (m)")
    legend = axes[1].get_legend_handles_labels()
    fig.legend(legend[0], legend[1], loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.02),
               handlelength=2.4, columnspacing=1.0, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    save(fig, "snr_sir")


def fig_timing():
    onset = load_json("gate_onset.json")
    timing = load_json("gate_timing.json")
    fig = plt.figure(figsize=(3.45, 2.05))
    axes = fig.subplots(1, 2)
    ax = axes[0]
    offsets = np.array(onset["offsets"])
    curves = [("dec k7", "decoupled, causal", BLUE, "-"), ("dec la16", "decoupled, look-ahead", BLUE, (0, (3, 1.5))),
              ("sel k7", "Mamba-style, causal", ORANGE, "-")]
    for curve in curves:
        r = onset[curve[0]]
        ax.plot(offsets, np.array(r["curve"]) / r["before"], color=curve[2], lw=1.1, ls=curve[3], label=curve[1])
    ax.axvline(0, color=INK, lw=0.6)
    ax.axvline(-16, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.text(-16, 1.13, "oracle", fontsize=6, ha="center", va="bottom", color=INK, clip_on=False)
    ax.text(0, 1.13, "entry", fontsize=6, ha="center", va="bottom", color=INK, clip_on=False)
    ax.set_xlim(-32, 32)
    ax.set_ylim(0, 1.12)
    ax.set_xticks([-32, -16, 0, 16, 32])
    ax.set_xlabel("offset from entry (samples)")
    ax.set_ylabel(r"$\Delta_n$ / level before burst")
    ax.set_title("(a)", fontsize=8, loc="left", pad=2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    clean_axes(ax)
    legend = ax.get_legend_handles_labels()
    fig.legend(legend[0], legend[1], loc="upper center", ncol=3, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=1.2)
    ax = axes[1]
    leads = timing["leads"]
    table = timing["rmse"]
    conds = COND_NAMES[1:]
    for v in PLACEMENTS:
        ref = np.array([[table[f"{v}|16"][str(s)][c] for c in conds] for s in SEEDS3])
        ys = []
        for lead in leads:
            r = np.array([[table[f"{v}|{lead}"][str(s)][c] for c in conds] for s in SEEDS3])
            ys.append(float(np.exp(np.mean(np.log(r / ref)))))
        st = STYLE[v]
        ax.plot([-lead for lead in leads], ys, color=st["color"], lw=0.9, marker=st["marker"], ms=3.0,
                mec=st["color"], mfc=st["mfc"], mew=0.8, label=SHORT[v])
    ax.set_yscale("log")
    ax.set_ylim(0.7, 60)
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    plain_log_ticks(ax.yaxis)
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_xticks([-64, -32, -16, 0, 16])
    ax.set_xlabel("closing offset (samples)")
    ax.set_ylabel("error / trained timing")
    ax.set_title("(b)", fontsize=8, loc="left", pad=2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    clean_axes(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.9)
    save(fig, "timing")


def masked_ls_tuned():
    """Per test SNR, the geometric mean over the seven conditions of the RMSE of masked LS (tuned detector)."""
    out = []
    for snr in SNRS:
        cl = np.load(os.path.join(RUNS, "classic", f"classic_snr{snr}_n2000.npz"))
        per = [np.sqrt(np.mean((cl[f"{c}/mask_ls_tuned"] - cl[f"{c}/R"]) ** 2)) for c in COND_NAMES]
        out.append(float(np.exp(np.mean(np.log(per)))))
    return np.array(out)


def fig_mixed():
    models = [
        {"label": "decoupled SSM, look-ahead", "tag": MIXED + "_k23_la16", "variant": "decoupled", "color": BLUE,
         "marker": "s", "face": "white", "ls": (0, (4, 2))},
        {"label": "decoupled SSM", "tag": MIXED, "variant": "decoupled", "color": BLUE, "marker": "s",
         "face": "white", "ls": "-"},
        {"label": "GRU", "tag": MIXED, "variant": "gru", "color": "#c98800", "marker": "v", "face": None, "ls": "-"},
        {"label": "1D ResNet", "tag": MIXED, "variant": "resnet", "color": "#1baf7a", "marker": "^", "face": None,
         "ls": "-"},
        {"label": "CNN", "tag": MIXED, "variant": "cnn", "color": "#008300", "marker": "D", "face": None, "ls": "-"},
        {"label": "Transformer", "tag": MIXED, "variant": "tfm", "color": "#e87ba4", "marker": "P", "face": None,
         "ls": "-"},
        {"label": "Mamba-style SSM", "tag": MIXED, "variant": "selective", "color": ORANGE, "marker": "o",
         "face": None, "ls": "-"},
        {"label": "MLP", "tag": MIXED, "variant": "mlp256", "color": "#6250d6", "marker": "X", "face": None,
         "ls": "-"}]
    for m in models:
        m["geo"] = np.array([geo_over_conditions(m["tag"], m["variant"], SEEDS3, str(s)) for s in SNRS])
    ls = masked_ls_tuned()
    i12 = SNRS.index(12)
    fig = plt.figure(figsize=(7.16, 2.35))
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    for y in range(len(models)):
        m = models[y]
        v = m["geo"][i12]
        ax.plot([v.min(), v.max()], [y, y], color=m["color"], lw=1.2)
        ax.plot(v.mean(), y, marker=m["marker"], ms=4.2, color=m["color"], mec=m["color"],
                mfc=m["face"] or m["color"], mew=0.9, ls="none")
        text = f"{v.mean():.2f} m" if v.mean() < 10 else f"{v.mean():.1f} m"
        ax.text(v.max() * 1.35, y, text, va="center", fontsize=6.5, color="#222222")
    ax.axvline(ls[i12], color="#0b0b0b", lw=0.8, ls=(0, (4, 2)))
    ax.text(ls[i12] * 1.15, len(models) - 1.2, f"masked LS\n{ls[i12]:.2f} m", fontsize=6.2, color="#0b0b0b",
            va="center")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m["label"] for m in models])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.set_xlabel("RMSE (m)")
    ax.set_title("(a) test SNR 12 dB", fontsize=8, loc="left", pad=3)
    ax.grid(axis="x", color=GRID, lw=0.5)
    plain_log_ticks(ax.xaxis)
    clean_axes(ax)
    ax = axes[1]
    for m in models:
        ax.plot(SNRS, m["geo"].mean(1), color=m["color"], lw=1.0, ls=m["ls"], marker=m["marker"], ms=3.2,
                mec=m["color"], mfc=m["face"] or m["color"], mew=0.8, label=m["label"])
    ax.plot(SNRS, ls, color="#0b0b0b", lw=0.9, ls=(0, (4, 2)), label="masked LS")
    ax.set_yscale("log")
    ax.set_ylim(0.08, 150)
    ax.set_xticks(SNRS)
    ax.set_xlabel("test SNR (dB)")
    ax.set_ylabel("RMSE (m)")
    ax.set_title("(b) RMSE against the test SNR", fontsize=8, loc="left", pad=3)
    ax.grid(axis="y", color=GRID, lw=0.5)
    plain_log_ticks(ax.yaxis)
    clean_axes(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5, handlelength=2.6)
    fig.tight_layout(w_pad=1.2)
    save(fig, "mixed")


def fig_sparc():
    models = [
        {"label": "decoupled", "tag": "snr12", "variant": "decoupled", "color": BLUE, "marker": "s", "face": "white"},
        {"label": "static transition", "tag": "snr12_sparc", "variant": "sparc_st", "color": "#0f8f7a",
         "marker": "^", "face": "white"},
        {"label": "retention only", "tag": "snr12_sparc", "variant": "sparc_ro", "color": "#0f8f7a", "marker": "v",
         "face": None},
        {"label": "SPARC-inspired", "tag": "snr12_sparc", "variant": "sparc", "color": "#c0307a", "marker": "D",
         "face": None},
        {"label": "no phase clock", "tag": "snr12_sparc", "variant": "sparc_nc", "color": "#7a4cc8", "marker": "P",
         "face": None},
        {"label": "Mamba-style", "tag": "snr12", "variant": "selective", "color": ORANGE, "marker": "o", "face": None}]
    fig = plt.figure(figsize=(7.16, 2.2))
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    for y in range(len(models)):
        m = models[y]
        v = geo_over_conditions(m["tag"], m["variant"], SEEDS3)
        ax.plot([v.min(), v.max()], [y, y], color=m["color"], lw=1.2)
        ax.plot(v.mean(), y, marker=m["marker"], ms=4.4, color=m["color"], mec=m["color"],
                mfc=m["face"] or m["color"], mew=0.9, ls="none")
        text = f"{v.mean():.2f} m" if v.mean() < 10 else f"{v.mean():.1f} m"
        ax.text(v.max() * 1.25, y, text, va="center", fontsize=6.5, color="#222222")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m["label"] for m in models])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, 150)
    ax.set_xlabel("RMSE (m)")
    ax.set_title("(a) training and test SNR 12 dB", fontsize=8, loc="left", pad=3)
    ax.grid(axis="x", color=GRID, lw=0.5)
    plain_log_ticks(ax.xaxis)
    clean_axes(ax)
    ax = axes[1]
    for m in models:
        g = np.array([geo_over_conditions(MIXED, m["variant"], SEEDS3, str(s)) for s in SNRS])
        ax.plot(SNRS, g.mean(1), color=m["color"], lw=1.0, marker=m["marker"], ms=3.4, mec=m["color"],
                mfc=m["face"] or m["color"], mew=0.8, label=m["label"])
    ax.set_yscale("log")
    ax.set_ylim(1, 150)
    ax.set_xticks(SNRS)
    ax.set_xlabel("test SNR (dB)")
    ax.set_ylabel("RMSE (m)")
    ax.set_title("(b) mixed-SNR training, RMSE against the test SNR", fontsize=8, loc="left", pad=3)
    ax.grid(axis="y", color=GRID, lw=0.5)
    plain_log_ticks(ax.yaxis)
    clean_axes(ax)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5, handlelength=2.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "sparc")


FIGURES = {"system": fig_system, "poles": fig_poles, "2x2": fig_2x2, "barrier": fig_barrier, "readout": fig_readout,
           "snr_sir": fig_snr_sir, "timing": fig_timing, "mixed": fig_mixed, "sparc": fig_sparc}


def main():
    for name in sys.argv[1:] or list(FIGURES):
        FIGURES[name]()
        print("wrote", name)


if __name__ == "__main__":
    main()
