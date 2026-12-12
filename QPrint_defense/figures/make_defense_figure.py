#!/usr/bin/env python3
"""Figure: attacker accuracy vs. latency overhead under simulated countermeasures (adaptive attacker).
Reads ../results/defenses.json (written by analysis/defenses.py); writes fig_defenses.pdf."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_p = [os.path.join(HERE, "..", d, "defenses.json") for d in ("results", "analysis")]
R = json.load(open(next(p for p in _p if os.path.exists(p))))

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage[libertine]{newtxmath}",
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "legend.fontsize": 6.4, "legend.frameon": False, "pdf.fonttype": 42,
})
INK, MUTED, GRID, CHANCE = "#1E2227", "#5C6470", "#E7E7E7", "#9AA1AB"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"

FAMS = [("Palette clusters", "palette k=", [10, 5, 2], C1, "o"),
        ("Bucketed padding", "bucket r=", [1.25, 1.5, 2.0, 4.0], C2, "s"),
        ("DP-shaped delay", "dp-delay eps=", [5.0, 2.0, 1.0, 0.5], C3, "^")]
LABEL = {"palette k=": "k={}", "bucket r=": "r={}", "dp-delay eps=": r"$\varepsilon$={}"}


def panel(ax, prefix, chance, title, ymax):
    base = R[f"{prefix}|none"]["acc_adaptive"]
    ct = R[f"{prefix}|constant-time"]
    ax.axhline(chance, color=CHANCE, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(1.0, chance - 1.2, "chance", color=MUTED, fontsize=5.8, va="top", ha="left")
    ax.plot(0.8, base, marker="*", ms=7, color=INK, ls="", zorder=4)
    ax.annotate("no defense", (0.8, base), xytext=(4, 2), textcoords="offset points", fontsize=6, color=INK)
    for lab, key, vals, col, mk in FAMS:
        pts = [(R[f"{prefix}|{key}{v}"]["overhead"], R[f"{prefix}|{key}{v}"]["acc_adaptive"], v) for v in vals
               if f"{prefix}|{key}{v}" in R]
        pts = sorted(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=3.8, lw=1.3,
                markeredgecolor="white", markeredgewidth=0.4, label=lab, zorder=3)
    ax.plot(ct["overhead"], ct["acc_adaptive"], marker="D", ms=4, color=C4, ls="", label="Constant time", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 6000); ax.set_ylim(chance - 8, ymax)
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1\\%", "10\\%", "100\\%", "1000\\%"])
    ax.set_xlabel("Latency overhead", color=INK)
    ax.set_title(title, color=INK, pad=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.95))
fig.subplots_adjust(left=0.12, right=0.99, top=0.73, bottom=0.21, wspace=0.32)
panel(axes[0], "L1|quantum", 50, "(a) Paradigm", 90)
panel(axes[1], "L2|qubits", 20, "(b) Qubit count", 60)
axes[0].set_ylabel(r"Adaptive attacker acc.\ (\%)", color=INK)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.01), columnspacing=1.0, handletextpad=0.3)
fig.savefig(os.path.join(HERE, "fig_defenses.pdf"))
print("ok")
