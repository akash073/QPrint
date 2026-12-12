#!/usr/bin/env python3
"""Regenerates Figures 3, 4 and 5 of the QPrint paper in one consistent style.

The numbers are the values reported in the original figures (row-normalised confusion
matrices, normalised feature importances, VQC test accuracies). Text is set with LaTeX
in Linux Libertine so the figures match the ACM body font and embed Type-1 fonts.

    python3 make_figures.py      # writes fig_confusion.pdf, fig_importance.pdf, fig_victim_accuracy.pdf
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}\usepackage{xcolor}",
    "font.family": "serif",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42,
})

INK = "#1E2227"       # primary text (matches Figure 1)
MUTED = "#5C6470"     # secondary text
GRID = "#E7E7E7"
BLUE = "#1F5A99"      # adversary blue from Figure 1
# sequential single-hue ramp (white at zero -> dark blue)
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#FFFFFF", "#E6F0FB", "#CCE3FD", "#9DC8F7", "#6AABF1", "#338CED", "#2370CD", "#1757AC", "#0E3D7E"])

MODELS = ["Random Forest", "Extra Trees", "Gradient Boosting", "DistilBERT"]

# ---------------------------------------------------------------- Figure 3 data
CIRC_LABELS = ["DR", "HE-CZ", "RX-RY", "RY-RZ"]
CIRC = {
    "Random Forest":     [[24.0, 0.0, 0.5, 75.4], [2.7, 14.2, 0.0, 83.1], [1.2, 5.7, 3.8, 89.4], [0.0, 0.0, 0.0, 100.0]],
    "Extra Trees":       [[13.2, 2.6, 0.1, 84.1], [0.1, 13.8, 0.0, 86.1], [0.0, 5.8, 3.1, 91.2], [0.0, 0.0, 0.0, 100.0]],
    "Gradient Boosting": [[3.2, 3.4, 20.0, 73.4], [0.0, 19.2, 12.4, 68.4], [0.0, 3.7, 8.3, 88.0], [0.0, 0.0, 0.9, 99.1]],
    "DistilBERT":        [[44.1, 5.7, 19.9, 30.3], [19.3, 20.3, 26.4, 34.0], [8.0, 3.7, 28.5, 59.8], [1.3, 0.4, 3.1, 95.2]],
}
CIRC_ACC = {"Random Forest": 35.58, "Extra Trees": 32.67, "Gradient Boosting": 32.69, "DistilBERT": 47.07}
QUB_LABELS = ["1", "2", "3", "4", "5"]
QUB = {
    "Random Forest":     [[56.1, 1.3, 15.2, 1.5, 25.9], [39.2, 0.3, 16.5, 4.0, 40.0], [24.2, 3.1, 21.3, 0.4, 51.0],
                          [17.5, 0.4, 11.6, 8.1, 62.3], [10.8, 4.1, 17.2, 0.2, 67.7]],
    "Extra Trees":       [[81.0, 1.6, 2.4, 0.9, 14.0], [58.4, 0.5, 6.0, 3.7, 31.4], [48.2, 0.0, 6.5, 0.3, 45.0],
                          [27.7, 0.0, 4.8, 0.1, 67.4], [21.6, 0.0, 1.7, 0.1, 76.6]],
    "Gradient Boosting": [[56.0, 2.5, 32.0, 0.3, 9.2], [31.3, 1.6, 27.1, 4.1, 35.9], [18.6, 7.5, 27.9, 0.2, 45.7],
                          [14.8, 3.5, 14.8, 10.6, 56.3], [12.7, 2.5, 27.5, 4.7, 52.6]],
    "DistilBERT":        [[53.9, 7.2, 6.9, 2.2, 29.8], [17.7, 23.7, 15.2, 6.3, 37.2], [14.5, 4.3, 24.9, 8.1, 48.3],
                          [11.0, 4.4, 9.4, 17.9, 57.3], [10.4, 4.3, 5.0, 10.9, 69.3]],
}
QUB_ACC = {"Random Forest": 30.48, "Extra Trees": 32.66, "Gradient Boosting": 29.60, "DistilBERT": 37.73}


def draw_cm(ax, M, labels, title, show_y, cell_fs):
    M = np.array(M)
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=100, aspect="equal")
    n = len(labels)
    for i in range(n):
        for j in range(n):
            v = M[i, j]
            txt = r"\textbf{%.0f}" % v if i == j else "%.0f" % v
            ax.text(j, i, txt, ha="center", va="center", fontsize=cell_fs,
                    color="white" if v >= 55 else (INK if v >= 1 else "#9AA1AB"))
    # 2px-style white gaps between cells
    for k in range(n + 1):
        ax.axhline(k - 0.5, color="white", lw=1.2)
        ax.axvline(k - 0.5, color="white", lw=1.2)
    # outline the diagonal (correct predictions)
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.6))
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=35 if max(len(l) for l in labels) > 2 else 0,
                       ha="right" if max(len(l) for l in labels) > 2 else "center", rotation_mode="anchor")
    ax.set_yticklabels(labels if show_y else [])
    ax.tick_params(length=0, pad=2, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7.5, color=INK, pad=3)


def figure_confusion():
    fig = plt.figure(figsize=(7.0, 3.75))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.055], hspace=0.78, wspace=0.12,
                          left=0.085, right=0.955, top=0.875, bottom=0.085)
    for r, (data, labels, accs, fs, row_title) in enumerate([
            (CIRC, CIRC_LABELS, CIRC_ACC, 7.0, r"\textbf{(a) Circuit family} \quad chance 25\%"),
            (QUB, QUB_LABELS, QUB_ACC, 6.4, r"\textbf{(b) Qubit count} \quad chance 20\%")]):
        row_axes = []
        for c, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[r, c]); row_axes.append(ax)
            draw_cm(ax, data[m], labels, r"%s \textcolor[HTML]{5C6470}{(%.1f\%%)}" % (m, accs[m]), c == 0, fs)
            if c == 0:
                ax.set_ylabel("True class", color=INK, labelpad=2)
            ax.set_xlabel("Predicted class", color=INK, labelpad=1.5)
        pos = row_axes[0].get_position()
        fig.text(0.012, pos.y1 + 0.058, row_title, ha="left", va="bottom", fontsize=8, color=INK)
    cax = fig.add_subplot(gs[:, 4])
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 25, 50, 75, 100]); cb.ax.tick_params(length=0, labelsize=6.5, colors=INK)
    cb.set_label(r"\% of true class", color=INK, fontsize=7)
    fig.savefig("fig_confusion.pdf")
    fig.savefig("fig_confusion.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 4 data
IMP = {
    r"(a) Paradigm \textcolor[HTML]{5C6470}{(Gradient Boosting)}": {
        "execution\\_time": 57.85, "ram\\_energy": 11.70, "cpu\\_cores\\_used": 10.29, "memory\\_footprint": 9.80,
        "total\\_energy": 5.43, "cpu\\_usage": 2.39, "ram\\_usage": 2.19, "cpu\\_energy": 0.32,
        "cpu\\_clock": 0.03, "cpu\\_temp": 0.00},
    r"(b) Qubit count \textcolor[HTML]{5C6470}{(DistilBERT)}": {
        "execution\\_time": 50.46, "memory\\_footprint": 27.37, "gpu\\_energy": 13.70, "ram\\_usage": 2.57,
        "cpu\\_energy": 2.34, "cpu\\_clock": 1.77, "total\\_energy": 0.82, "watts\\_estimated": 0.60,
        "cpu\\_cores\\_used": 0.20, "cpu\\_usage": 0.16, "ram\\_energy": 0.00},
    r"(c) Circuit family \textcolor[HTML]{5C6470}{(DistilBERT)}": {
        "memory\\_footprint": 69.45, "gpu\\_energy": 17.26, "execution\\_time": 6.66, "cpu\\_clock": 5.36,
        "cpu\\_usage": 0.79, "ram\\_energy": 0.39, "cpu\\_energy": 0.09, "watts\\_estimated": 0.00,
        "cpu\\_cores\\_used": 0.00, "total\\_energy": 0.00, "ram\\_usage": 0.00},
}
TOP_K = 6   # features shown per panel; the rest are summed into "other"


def figure_importance():
    fig = plt.figure(figsize=(7.0, 1.85))
    W = 7.0; lab = 0.86; plot = 1.36; gap = 0.13
    axes = [fig.add_axes([(0.02 + k * (lab + plot + gap) + lab) / W, 0.19, plot / W, 0.66]) for k in range(3)]
    for ax, (title, d) in zip(axes, IMP.items()):
        items = sorted(d.items(), key=lambda kv: -kv[1])
        top, rest = items[:TOP_K], items[TOP_K:]
        names = [r"\texttt{%s}" % k for k, _ in top] + [r"\textit{%d others}" % len(rest)]
        vals = [v for _, v in top] + [sum(v for _, v in rest)]
        y = np.arange(len(vals))[::-1]
        colors = [BLUE] * len(top) + ["#B9C0C9"]
        ax.barh(y, vals, height=0.62, color=colors, edgecolor="none")
        for yi, v in zip(y, vals):
            ax.text(v + 1.5, yi, "%.1f" % v, va="center", ha="left", fontsize=6.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.0, color=INK)
        ax.set_xlim(0, 85); ax.set_xticks([0, 20, 40, 60, 80])
        ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=2); ax.tick_params(axis="x", colors=MUTED)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.set_xlabel(r"Normalised importance (\%)", color=INK, labelpad=1.5)
        ax.set_title(title, fontsize=7.6, color=INK, pad=4, x=0.30)
    fig.savefig("fig_importance.pdf")
    fig.savefig("fig_importance.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 5 data
VQC_FAMS = ["RY-RZ Linear", "RX-RY Ring", "HE-CZ", "Data Re-upl."]
VQC_ACC = np.array([[66.67, 61.11, 69.44, 70.83, 79.17],
                    [72.22, 66.67, 76.39, 72.22, 72.22],
                    [68.06, 76.39, 77.78, 68.06, 66.67],
                    [72.22, 69.44, 79.17, 70.83, 65.28]])


def figure_victim():
    fig, ax = plt.subplots(figsize=(3.33, 1.45))
    fig.subplots_adjust(left=0.235, right=0.90, top=0.97, bottom=0.20)
    im = ax.imshow(VQC_ACC, cmap=SEQ, vmin=50, vmax=90, aspect="auto")
    for i in range(VQC_ACC.shape[0]):
        for j in range(VQC_ACC.shape[1]):
            v = VQC_ACC[i, j]
            ax.text(j, i, "%.1f" % v, ha="center", va="center", fontsize=6.8,
                    color="white" if v >= 74 else INK)
    for k in range(6):
        ax.axvline(k - 0.5, color="white", lw=1.2)
    for k in range(5):
        ax.axhline(k - 0.5, color="white", lw=1.2)
    ax.set_xticks(range(5)); ax.set_xticklabels(["1", "2", "3", "4", "5"])
    ax.set_yticks(range(4)); ax.set_yticklabels(VQC_FAMS)
    ax.set_xlabel("Qubits", color=INK, labelpad=1.5)
    ax.tick_params(length=0, pad=2, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False); cb.set_ticks([50, 60, 70, 80, 90])
    cb.ax.tick_params(length=0, labelsize=6.3, colors=INK)
    cb.set_label(r"Test accuracy (\%)", color=INK, fontsize=6.8)
    fig.savefig("fig_victim_accuracy.pdf")
    fig.savefig("fig_victim_accuracy.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    figure_confusion()
    figure_importance()
    figure_victim()
    print("ok")
