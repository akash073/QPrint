#!/usr/bin/env python3
"""Figures for the new analyses (Sections 6.1, 6.3, 6.4).

Reads the result files written by the scripts in ../analysis/ (stored in ../results/) and writes six column-width PDFs:
  fig_drift.pdf, fig_ablation.pdf, fig_timing_gates.pdf, fig_observations.pdf,
  fig_perdevice.pdf, fig_transfer.pdf
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "..", "results")
load = lambda f: json.load(open(os.path.join(A, f)))

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}\usepackage{xcolor}",
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "legend.fontsize": 6.6, "legend.frameon": False, "pdf.fonttype": 42,
})
INK, MUTED, GRID, CHANCE = "#1E2227", "#5C6470", "#E7E7E7", "#9AA1AB"
# validated categorical order (blue, orange, aqua, violet); never colour alone: markers + direct labels
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#E6F0FB", "#CCE3FD", "#9DC8F7", "#6AABF1",
                                                "#338CED", "#2370CD", "#1757AC", "#0E3D7E"])
W = 3.33  # ACM column width (in)


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK)
    if grid:
        (ax.yaxis if grid == "y" else ax.xaxis).grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(HERE, name))
    plt.close(fig)


# ------------------------------------------------------------------ 1. run-order drift
def fig_drift():
    d = load("figdata.json")["drift"]
    order = [f"{f}_{q}" for f in ["RY-RZ", "RX-RY", "HE-CZ", "DR"] for q in range(1, 6)]
    fig, ax = plt.subplots(figsize=(W, 1.75))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.86, bottom=0.2)
    curves = []
    for dev, v in d.items():
        if len(v["mem"]) != 20 or v["pos"] != list(map(float, range(1, 21))):
            continue  # devices that re-ran configurations have interleaved positions
        y = np.array(v["mem"]); curves.append(y)
        ax.plot(range(1, len(y) + 1), y, color="#B9C0C9", lw=0.6, zorder=1)
    med = np.median(np.vstack(curves), axis=0)
    ax.plot(range(1, 21), med, color=C1, lw=1.8, zorder=3, marker="o", ms=2.6)
    ax.text(20.3, med[-1], "median", color=C1, va="center", ha="left", fontsize=6.6)
    for k in range(1, 4):
        ax.axvline(5 * k + 0.5, color=GRID, lw=0.8, zorder=0)
    for k, f in enumerate(["RY-RZ", "RX-RY", "HE-CZ", "DR"]):
        ax.text(3 + 5 * k, 1.02, f + r" $\cdot$ 1--5\,q", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6.4, color=MUTED)
    ax.set_xlim(0.5, 22.5); ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(min(-2, np.vstack(curves).min() - 1), np.vstack(curves).max() + 2)
    ax.text(0.99, 0.04, f"{len(curves)} devices", transform=ax.transAxes, ha="right", fontsize=6, color=MUTED)
    ax.set_xlabel("Position of configuration in the collection run", color=INK)
    ax.set_ylabel(r"$\Delta$ memory (MB)", color=INK)
    style(ax)
    save(fig, "fig_drift.pdf")


# ------------------------------------------------------------------ 2. feature-set ablation (dot plot)
def fig_ablation():
    a2 = load("ablate_l2.json"); a1 = load("l1.json")
    sets = [("Timing only", "T: timing only", "T: timing only"),
            ("+ CPU stats + energy", "T+E+C: + CPU stats", "T+C+E: + energy"),
            ("All except memory", "All 11 minus memory", "All 10 minus memory"),
            ("All features", "All 11 (paper)", "All 10 (paper)")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.6), sharey=True)
    fig.subplots_adjust(left=0.285, right=0.985, top=0.80, bottom=0.25, wspace=0.18)
    y = np.arange(len(sets))[::-1]
    panels = [("Paradigm", 50, None), ("Qubit count", 20, "qubits"), ("Circuit family", 25, "family")]
    for ax, (title, chance, tgt) in zip(axes, panels):
        ax.axvline(chance, color=CHANCE, lw=0.8, ls=(0, (3, 2)), zorder=0)
        for yi, (lab, k2, k1) in zip(y, sets):
            if tgt is None:
                ax.plot(a1[k1]["acc"], yi, "o", color=C1, ms=4.2, zorder=3)
            else:
                et, hgb = a2[f"{k2}|{tgt}|et"]["acc"], a2[f"{k2}|{tgt}|hgb"]["acc"]
                ax.plot([et, hgb], [yi, yi], color="#C9CED6", lw=1.0, zorder=1)
                ax.plot(et, yi, "s", color=C2, ms=3.6, zorder=3)
                ax.plot(hgb, yi, "o", color=C1, ms=4.2, zorder=3)
        ax.set_title(title, color=INK, pad=9)
        ax.set_xlim((45, 95) if tgt is None else (15, 45))
        ax.set_xticks([50, 70, 90] if tgt is None else [20, 30, 40])
        ax.text(chance, len(sets) - 0.42, "chance", ha="center", va="bottom", fontsize=5.6, color=MUTED)
        style(ax, grid="x"); ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(sets) - 0.4)
    axes[0].set_yticks(y); axes[0].set_yticklabels([s[0] for s in sets], color=INK)
    fig.text(0.635, 0.02, r"Accuracy on unseen devices (\%)", ha="center", color=INK)
    h1 = plt.Line2D([], [], marker="o", color=C1, ls="", ms=4, label="HGB")
    h2 = plt.Line2D([], [], marker="s", color=C2, ls="", ms=3.5, label="Extra Trees")
    fig.legend(handles=[h1, h2], loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, handletextpad=0.2)
    save(fig, "fig_ablation.pdf")


# ------------------------------------------------------------------ 3. timing vs gate count
def fig_timing_gates():
    rows = load("figdata.json")["timing_gates"]
    fams = [("RY-RZ", C1, "o"), ("RX-RY", C2, "s"), ("HE-CZ", C3, "^"), ("DR", C4, "D")]
    fig, ax = plt.subplots(figsize=(W, 1.95))
    fig.subplots_adjust(left=0.17, right=0.86, top=0.96, bottom=0.2)
    for fam, col, mk in fams:
        r = sorted([x for x in rows if x["fam"] == fam], key=lambda x: x["q"])
        g = [x["gates"] for x in r]; m = [x["med"] for x in r]
        lo = [x["med"] - x["q25"] for x in r]; hi = [x["q75"] - x["med"] for x in r]
        ax.errorbar(g, m, yerr=[lo, hi], color=col, lw=1.2, marker=mk, ms=3.6, capsize=1.5,
                    elinewidth=0.6, markeredgecolor="white", markeredgewidth=0.4)
        ax.text(g[-1] + 2.5, m[-1], fam, color=INK, va="center", fontsize=6.8)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    ax.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 5]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: (r"%g$\times$" % v)))
    ax.set_xlabel("Gates per inference", color=INK)
    ax.set_ylabel("Relative time", color=INK)
    style(ax)
    save(fig, "fig_timing_gates.pdf")


# ------------------------------------------------------------------ 4. repeated observations
def fig_observations():
    f = load("final_l2.json")
    ks = [1, 5, 10, 25, 50]
    series = [("Qubit count", "qubits", C1, "o", 20), ("Circuit family", "family", C2, "s", 25),
              ("Configuration", "config", C3, "^", 100 / 19)]
    fig, ax = plt.subplots(figsize=(W, 1.8))
    fig.subplots_adjust(left=0.13, right=0.79, top=0.95, bottom=0.21)
    for lab, key, col, mk, ch in series:
        acc = [f[key]["agg"][str(k)]["acc"] for k in ks]
        ax.plot(ks, acc, color=col, marker=mk, ms=3.6, lw=1.5, markeredgecolor="white", markeredgewidth=0.4)
        ax.axhline(ch, color=col, lw=0.6, ls=(0, (3, 2)), alpha=0.7)
        ax.text(57, acc[-1], lab, color=INK, va="center", fontsize=6.8)
    ax.text(1.05, 6.5, "dashed: chance for each target", fontsize=5.8, color=MUTED, va="bottom")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlim(0.85, 55); ax.set_ylim(0, 65)
    ax.set_xlabel("Observed inferences of the victim", color=INK)
    ax.set_ylabel(r"Accuracy (\%)", color=INK)
    style(ax)
    save(fig, "fig_observations.pdf")


# ------------------------------------------------------------------ 5. per-device accuracy
def fig_perdevice():
    p = load("figdata.json")["perdev"]
    conds = [("unseen", "Unseen\ndevice"), ("calib", "Host\ncalibration"), ("matched", "Matched\nhardware")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    rng = np.random.default_rng(1)
    for ax, (tgt, title, ch) in zip(axes, [("qubits", "Qubit count", 20), ("family", "Circuit family", 25)]):
        ax.axhline(ch, color=CHANCE, lw=0.8, ls=(0, (3, 2)))
        for i, (c, lab) in enumerate(conds):
            v = np.array(list(p[f"{c}|{tgt}"].values()))
            x = i + rng.uniform(-0.17, 0.17, len(v))
            ax.scatter(x, v, s=7, color=C1, alpha=0.55, edgecolors="none", zorder=2)
            ax.plot([i - 0.27, i + 0.27], [np.median(v)] * 2, color=INK, lw=1.4, zorder=3)
            ax.text(i + 0.3, np.median(v), f"{np.median(v):.0f}", fontsize=6.2, color=INK, va="center")
        ax.set_xticks(range(3)); ax.set_xticklabels([c[1] for c in conds], fontsize=6.4)
        ax.set_title(title, color=INK, pad=3); ax.set_xlim(-0.5, 2.6); ax.set_ylim(0, 100)
        style(ax); ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel(r"Per-device accuracy (\%)", color=INK)
    save(fig, "fig_perdevice.pdf")


# ------------------------------------------------------------------ 6. Level-1 transfer
def fig_transfer():
    t = load("l1.json")
    names = ["MNIST", "FashionMNIST", "CIFAR10"]; short = ["MNIST", "Fashion", "CIFAR"]
    M = np.array([[t["dataset_transfer"][f"{a}->{b}"] for b in names] for a in names])
    fig = plt.figure(figsize=(W, 1.6))
    ax = fig.add_axes([0.20, 0.22, 0.36, 0.62])
    ax.imshow(M, cmap=SEQ, vmin=50, vmax=100)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.8,
                    color="white" if M[i, j] > 80 else INK, fontweight="bold" if i == j else "normal")
    for k in range(4):
        ax.axhline(k - 0.5, color="white", lw=1.2); ax.axvline(k - 0.5, color="white", lw=1.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(short, fontsize=6.3)
    ax.set_yticks(range(3)); ax.set_yticklabels(short, fontsize=6.3)
    ax.set_xlabel("Test dataset", color=INK, labelpad=1.5); ax.set_ylabel("Train dataset", color=INK, labelpad=1.5)
    ax.tick_params(length=0, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(r"(a) Across datasets (\%)", color=INK, pad=3, fontsize=7.4)
    bx = fig.add_axes([0.70, 0.22, 0.28, 0.62])
    vals = [t["T+C: + CPU stats"]["acc"], t["model_transfer"]["CNN pair->YOLO pair"], t["model_transfer"]["YOLO pair->CNN pair"]]
    labs = ["Same\nmodels", r"CNN$\to$\\YOLO", r"YOLO$\to$\\CNN"]
    labs = ["Same\nmodels", "CNN to\nYOLO", "YOLO to\nCNN"]
    bars = bx.bar(range(3), vals, width=0.6, color=[C1, "#9DC8F7", "#9DC8F7"])
    for i, v in enumerate(vals):
        bx.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.4, color=INK)
    bx.axhline(50, color=CHANCE, lw=0.8, ls=(0, (3, 2)))
    bx.set_ylim(0, 100); bx.set_xticks(range(3)); bx.set_xticklabels(labs, fontsize=6.0)
    bx.set_title("(b) Across models", color=INK, pad=3, fontsize=7.4)
    style(bx); bx.tick_params(axis="x", length=0)
    save(fig, "fig_transfer.pdf")


if __name__ == "__main__":
    for f in (fig_drift, fig_ablation, fig_timing_gates, fig_observations, fig_perdevice, fig_transfer):
        f(); print("ok", f.__name__)
