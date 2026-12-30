"""Draw two paper figures from the raw result files:

  fig_contam  CWRU load change, AUROC against stream contamination, gate on/off
  fig_tpr     detection rate at matched 1% / 5% false-alarm rates

Reads results/*.csv and writes PDF + PNG to figures/.
Runs from any directory:  python make_figures_rates.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REV = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figures")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", name)


def fig_contam():
    # gate codes in cwru_adapt_gated.csv (see run_adaptation_gated.py):
    # 0 = no gate, 2 = the deployed alarm gate, 3 = trimming variant (not in the paper)
    series = [(2, "alarm gate ON (deployed)", "tab:blue", "o", -0.09),
              (0, "gate OFF", "tab:red", "s", 0.09)]
    g = pd.read_csv(os.path.join(REV, "cwru_adapt_gated.csv"))
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for code, label, color, marker, dx in series:
        d = g[g.gate == code]
        # 2 loads x 5 seeds x 4 levels: stop rather than draw an empty series
        assert len(d) == 40, f"{label}: expected 40 runs, found {len(d)}"
        a = d.groupby("contam").auroc.agg(["mean", "std"])
        ax.errorbar(100 * a.index + dx, a["mean"], yerr=a["std"], color=color,
                    marker=marker, ms=5.5, lw=1.6, elinewidth=1.0, capsize=3,
                    label=label)
    ax.set_xticks([0, 2, 5, 10])
    ax.set_xlim(-0.5, 10.5)
    ax.set_yticks(np.arange(0.3, 1.01, 0.1))
    ax.set_ylim(0.25, 1.12)
    ax.set_xlabel("fault fraction in the update stream (%)")
    ax.set_ylabel("AUROC after adaptation\n(mean ± std)")
    ax.set_title("CWRU load change: the alarm gate protects the update")
    fig.legend(loc="upper center", bbox_to_anchor=(0.53, -0.04), ncol=2)
    save(fig, "fig_contam")


def fig_tpr():
    methods = [("muGLAD int8", "µGLAD int8"),
               ("k-means int8 + cal", "k-means int8 + cal"),
               ("Tiny autoencoder int8 (tuned)", "autoencoder int8"),
               ("CBLOF (int8, calib.)", "CBLOF int8"),
               ("HBOS (int8, calib.)", "HBOS int8"),
               ("Mahalanobis (int8, calib.)", "Mahalanobis int8"),
               ("PCA (int8, calib.)", "PCA int8"),
               ("Summary LOF (int8, calib.)", "summary LOF int8"),
               ("OC-SVM (RBF)", "OC-SVM f32"),
               ("LOF", "LOF f32"),
               ("Isolation Forest", "Isol. Forest f32")]
    # dark = 1% FPR, light = 5% FPR; blue = muGLAD, grey = every other method
    blue, grey = ("#1f77b4", "#a6cbe6"), ("#6e6e6e", "#cfcfcf")
    mean = pd.read_csv(os.path.join(REV, "seeds5.csv")).groupby(
        ["dataset", "method"])[["tpr_at_fpr1", "tpr_at_fpr5"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True)
    x, w = np.arange(len(methods)), 0.4
    for ax, dsn, title in zip(axs, ["ai4i", "ecg"], ["AI4I 2020", "MIT-BIH ECG"]):
        for j, col in enumerate(["tpr_at_fpr1", "tpr_at_fpr5"]):
            vals = [mean.loc[(dsn, m), col] for m, _ in methods]
            shades = [blue if m == "muGLAD int8" else grey for m, _ in methods]
            ax.bar(x + (j - 0.5) * w, vals, w, color=[s[j] for s in shades],
                   edgecolor=[s[0] for s in shades], linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in methods], rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=7.5)
        ax.tick_params(axis="x", length=2, pad=2)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axs[0].set_ylim(0, 0.65)
    axs[0].set_ylabel("detection rate (TPR)")
    fig.subplots_adjust(wspace=0.06)
    pair = [tuple(Patch(facecolor=c[j], edgecolor=c[0], linewidth=0.5) for c in (blue, grey))
            for j in (0, 1)]
    fig.legend(pair, ["TPR at 1% FPR (dark)", "TPR at 5% FPR (light)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)},
               loc="upper center", bbox_to_anchor=(0.51, -0.22), ncol=2, handlelength=2.6)
    save(fig, "fig_tpr")


if __name__ == "__main__":
    fig_contam()
    fig_tpr()
