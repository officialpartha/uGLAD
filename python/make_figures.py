"""Draw seven paper figures from the current results (seeds5.csv, drift_summary.csv):

  fig_auroc_bars  five-seed AUROC per dataset
  fig_cd          mean AUROC ranks with the Nemenyi critical difference
  fig_pareto      AUROC against stored model size
  fig_drift       synthetic drift study
  fig_roc         ROC curves, seed 0
  fig_nab2        NAB machine temperature, alarms and fused rank, seed 0
  fig_ecg2        MIT-BIH record 213, ectopic beats and deployed score, seed 0

The last three refit the seed-0 models exactly as run_comparison.py does and stop if
the refitted scores disagree with seeds5.csv. Every int8 curve and alarm uses the
deployed score: 64-level rank first, raw score as tie-break (common.tb_composite).

Runs from any directory:  python make_figures.py [figure names]
"""
import importlib.util
import json
import os
import sys
import types
import zlib

import numpy as np
import pandas as pd

from make_figures_rates import REV, ROOT, plt, save   # shared style and output folder

if importlib.util.find_spec("wfdb") is None:
    # medical_data imports wfdb only to download records; the beat features are cached
    sys.modules["wfdb"] = types.ModuleType("wfdb")

CACHE = os.path.join(ROOT, "results", "cache")
CFG = {"cm": dict(D=32, K=32, nu=0.05), "ecg": dict(D=64, K=64, nu=0.02, k_p=8)}
AE = "Tiny autoencoder int8 (tuned)"                   # the equal-budget autoencoder
DATASETS = [("synthetic", "Synthetic\nvibration"), ("ai4i", "AI4I 2020"),
            ("nab-machine", "NAB\nmachine"), ("nab-ambient", "NAB\nambient"),
            ("ecg", "MIT-BIH\nECG")]
# int8 methods in colour, float32 references in grey
BLUE, ORANGE, PURPLE, RED = "#1f77b4", "#e07b00", "#9467bd", "#d62728"
INK, BAND = "#333333", "#fbd5a5"


# ---------------------------------------------------------------- data and scores
def seeds5():
    return pd.read_csv(os.path.join(REV, "seeds5.csv"))


def jitter(v, seed, tag):
    """Same tiny seeded noise as run_comparison.py (it only orders exact ties)."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed * 1000 + zlib.crc32(tag.encode()))
    return v + rng.uniform(0.0, max(1e-6 * (v.max() - v.min()), 1e-6), len(v))


def load_nab(name):
    """data.load_nab plus what the figure needs: the raw series, the centre sample of every
    test window, and each labelled window as its first and last sample."""
    import data as D
    Xtr, Xte, y, _ = D.load_nab(name)
    df = pd.read_csv(os.path.join(CACHE, name + ".csv"))
    v, sec = df.value.values.astype(float), D.unix_seconds(df.timestamp)
    with open(os.path.join(CACHE, "combined_windows.json")) as f:
        lab = [D.unix_seconds(pair) for pair in json.load(f)[f"realKnownCause/{name}.csv"]]
    windows = [(int(np.argmax(sec >= a)), int(len(sec) - 1 - np.argmax(sec[::-1] <= b)))
               for a, b in lab]
    centre = np.arange(0, len(v) - 48 + 1, 4) + 24
    return dict(Xtr=Xtr, Xte=Xte, y=y, centre=centre[len(Xtr):], v=v, windows=windows)


def outside_training_range(d):
    """Per test window: does it hold a value outside the range seen in training?
    Also returns the number of training samples and that range."""
    v, n = d["v"], 4 * (len(d["Xtr"]) - 1) + 48
    lo, hi = v[:n].min(), v[:n].max()
    w = [v[c - 24:c + 24] for c in d["centre"]]
    return np.array([x.min() < lo or x.max() > hi for x in w]), n, lo, hi


def muglad(Xtr, cfg, seed):
    """Fitted int8 model, its scoring function and its own 99% training threshold."""
    import uglad as U
    from common import tb_composite
    q = U.UGLADQuant(U.UGLAD(**cfg, seed=seed).fit(Xtr))
    Qtr = q._q(Xtr)
    refG, refL = q._score_global_int(Qtr), q._score_local_int(Qtr)

    def score(X):
        uG, uL = q.branch_scores(X)
        Q = q._q(X)
        return np.maximum(tb_composite(uG, q._score_global_int(Q), refG),
                          tb_composite(uL, q._score_local_int(Q), refL))
    return score, float(np.quantile(score(Xtr), 0.99))


def check_row(dsn, seed, method, s, y, thr=None):
    """Stop when a refitted score no longer reproduces its row in seeds5.csv."""
    from common import auroc, tpr_at_fpr
    d = seeds5()
    r = d[(d.dataset == dsn) & (d.seed == seed) & (d.method == method)].iloc[0]
    got = dict(auroc=auroc(s, y), tpr_at_fpr1=tpr_at_fpr(s, y, 0.01)[0],
               tpr_at_fpr5=tpr_at_fpr(s, y, 0.05)[0])
    if thr is not None:
        got["fpr_deploy"] = float((s[y == 0] >= thr).mean())
    for k, v in got.items():
        assert abs(v - r[k]) < 1e-3, f"{dsn} {method} seed {seed}: {k} {v:.4f}, csv {r[k]:.4f}"


def roc_scores(dsn, seed=0):
    """Test scores behind the ROC figure, computed as in run_comparison.py."""
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    from common import TinyAE, kmeans_int8_cal, load_ecg, tb_composite
    import data as D
    cfg = CFG["ecg" if dsn == "ecg" else "cm"]
    Xtr, Xte, y = (load_ecg(seed=seed) if dsn == "ecg" else D.load_ai4i())[:3]
    S = {"muGLAD int8": muglad(Xtr, cfg, seed)[0](Xte)}
    d, u, _, _ = kmeans_int8_cal(Xtr, Xte, K=cfg["K"], seed=seed)
    ref = kmeans_int8_cal(Xtr, Xtr, K=cfg["K"], seed=seed)[0]
    S["k-means int8 + cal"] = tb_composite(u, d, ref)
    e = seeds5()
    e = e[(e.dataset == dsn) & (e.seed == seed) & (e.method == AE)]
    h = int(e.extra.iloc[0].split()[0].split("=")[1])              # equal-budget width
    S[AE] = TinyAE(h=h, seed=seed, epochs=2000).fit_int8(Xtr).score_int8(Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    S["OC-SVM (RBF)"] = -OneClassSVM(kernel="rbf", nu=cfg["nu"], gamma="scale").fit(A).decision_function(B)
    S["LOF"] = -LocalOutlierFactor(novelty=True, n_neighbors=20).fit(A).decision_function(B)
    S["Isolation Forest"] = -IsolationForest(n_estimators=50, random_state=seed).fit(A).score_samples(B)
    for m in S:
        S[m] = jitter(S[m], seed, m)
        check_row(dsn, seed, m, S[m], y)
    return S, y


# ---------------------------------------------------------------- summary figures
def fig_auroc_bars():
    methods = [("muGLAD int8", "µGLAD int8", BLUE), ("k-means int8 + cal", "k-means int8 + cal", ORANGE),
               (AE, "autoencoder int8 (equal budget)", PURPLE),
               ("OC-SVM (RBF)", "OC-SVM float32", "#6e6e6e"), ("LOF", "LOF float32", "#cfcfcf")]
    g = seeds5().groupby(["dataset", "method"]).auroc.agg(["mean", "std", "count"])
    fig, ax = plt.subplots(figsize=(5.4, 2.5))
    w = 0.16
    for j, (m, label, color) in enumerate(methods):
        r = g.loc[[(d, m) for d, _ in DATASETS]]
        assert (r["count"] == 5).all(), f"{m}: five seeds expected"
        x = np.arange(len(DATASETS)) + (j - 2) * w
        ax.bar(x, r["mean"] - 0.5, 0.9 * w, bottom=0.5, color=color, label=label)
        ax.errorbar(x, r["mean"], yerr=r["std"], fmt="none", ecolor="#111111", elinewidth=0.8, capsize=1.8)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([lab for _, lab in DATASETS])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("AUROC (0.5 = chance)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.51, -0.05), ncol=3, columnspacing=1.4, handlelength=1.3)
    save(fig, "fig_auroc_bars")


def fig_cd():
    from scipy.stats import rankdata, studentized_range
    names = {"muGLAD int8": "µGLAD int8", "muGLAD float": "µGLAD float32", AE: "autoencoder int8",
             "k-means int8 + cal": "k-means int8 + cal", "OC-SVM (RBF)": "OC-SVM float32",
             "LOF": "LOF float32", "Isolation Forest": "Isol. Forest float32"}
    mean = seeds5().groupby(["dataset", "method"]).auroc.mean().unstack()
    mean = mean.loc[[d for d, _ in DATASETS], list(names)]
    # rounding to 8 digits only keeps real ties (two methods at 1.0) free of float noise
    rank = pd.Series(np.mean([rankdata(-np.round(v, 8)) for v in mean.values], axis=0), index=mean.columns)
    n, k = mean.shape
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    assert rank.max() - rank.min() < cd, "the single bar below joins all methods"
    # the two methods tied at 3.9 go to opposite sides, so their lines do not hide each other
    left = [m for m in rank.sort_values().index if rank[m] < 4.2 and m != "muGLAD int8"]
    right = [m for m in rank.sort_values(ascending=False).index if m not in left]
    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    ax.axis("off")
    ax.set_xlim(-0.75, 8.75)
    ax.set_ylim(-3.5, 1.75)
    ax.plot([1, k], [0, 0], color=INK, lw=1)
    for i in range(1, k + 1):
        ax.plot([i, i], [0, 0.16], color=INK, lw=1)
        ax.text(i, 0.24, str(i), ha="center", va="bottom", fontsize=8)
    ax.text(0.8, 0, "best", ha="right", va="center", fontsize=8, color=INK)
    ax.text(k + 0.2, 0, "worst", ha="left", va="center", fontsize=8, color=INK)
    ax.text(1 + cd + 0.25, 1.15, "mean AUROC rank", ha="left", va="center", fontsize=8.5)
    ax.plot([1, 1 + cd], [1.15, 1.15], color=INK, lw=1.4)
    for x in (1, 1 + cd):
        ax.plot([x, x], [1.03, 1.27], color=INK, lw=1.4)
    ax.text(1 + cd / 2, 1.25, f"critical difference = {cd:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.plot([rank.min() - 0.06, rank.max() + 0.06], [-0.4, -0.4], color=INK, lw=3.2, solid_capstyle="butt")
    for side, sign, group in ((0.9, -1, left), (k + 0.1, 1, right)):
        for i, m in enumerate(group):
            y, own = -1.0 - 0.72 * i, m == "muGLAD int8"
            ax.plot([rank[m], rank[m], side], [0, y, y], color=BLUE if own else "#7a7a7a",
                    lw=1.8 if own else 0.9, zorder=3 if own else 2)
            ax.text(side + 0.1 * sign, y, f"{names[m]}  {rank[m]:.1f}", va="center",
                    ha="right" if sign < 0 else "left", fontsize=8.5, weight="bold" if own else "normal")
    save(fig, "fig_cd")


def fig_pareto():
    # method: label, then its offset in points and alignment for AI4I and for ECG
    # {0} and {1} are K and 4K, the k-means sizes in run_comparison.py: 32 and 128, but 64 and 256
    # on ECG (the row name in seeds5.csv says K=128 for every dataset)
    right, left = (6, 0, "left", "center"), (-6, 0, "right", "center")
    int8 = {"k-means int8 + cal": ("CBLOF,\nk-means K={0}", (-13, 5, "center", "bottom"), (-22, -5, "left", "top")),
            "CBLOF (int8, calib.)": ("", None, None),          # shares the label above
            "k-means int8 + cal (K=128)": ("k-means K={1}", right, right),
            AE: ("autoencoder", right, (12, 2, "left", "center")),
            "Summary LOF (int8, calib.)": ("summary LOF", (10, -5, "right", "top"), (9, -2.5, "left", "center")),
            "HBOS (int8, calib.)": ("HBOS", (1, 4, "center", "bottom"), left),
            "Mahalanobis (int8, calib.)": ("Mahalanobis", (-7, -5, "center", "top"), (10, -5, "right", "top")),
            "PCA (int8, calib.)": ("PCA", right, right)}
    f32 = {"OC-SVM (RBF)": ("OC-SVM", right, right), "LOF": ("LOF", right, left),
           "Isolation Forest": ("Isolation Forest", left, (0, -6, "center", "top"))}
    g = seeds5().groupby(["dataset", "method"])[["auroc", "kb"]].mean()
    fig, axs = plt.subplots(2, 1, figsize=(5.0, 4.5), sharex=True)
    for p, (ax, d, title) in enumerate(zip(axs, ["ai4i", "ecg"], ["AI4I 2020", "MIT-BIH ECG"])):
        K = CFG["ecg" if d == "ecg" else "cm"]["K"]
        for group, style in ((int8, dict(marker="o", mfc="#6e6e6e", mec="white", label="int8 baselines")),
                             (f32, dict(marker="s", mfc="white", mec="#6e6e6e", label="float32 references"))):
            r = g.loc[[(d, m) for m in group]]
            ax.plot(r.kb, r.auroc, ls="", ms=6, zorder=3, **style)
            for m, (label, *offsets) in group.items():
                if label:
                    dx, dy, ha, va = offsets[p]
                    ax.annotate(label.format(K, 4 * K), (g.kb[d, m], g.auroc[d, m]), (dx, dy), textcoords="offset points",
                                ha=ha, va=va, fontsize=7.5, color=INK, linespacing=1.0)
        x, y = g.loc[(d, "muGLAD int8"), ["kb", "auroc"]]
        ax.plot(x, y, "*", ms=12, color=BLUE, mec="white", mew=0.6, zorder=4, label="µGLAD int8 (deployed)")
        ax.annotate("µGLAD", (x, y), (0, 7), textcoords="offset points", ha="center", fontsize=8.5, weight="bold")
        ax.set_xscale("log")
        ax.set_ylabel("AUROC (five-seed mean)")
        ax.set_title(title, loc="left", pad=3)
    axs[0].set_yticks(np.arange(0.75, 0.91, 0.05))
    axs[0].set_ylim(0.74, 0.905)
    axs[1].set_ylim(0.57, 0.845)
    axs[1].set_xlim(0.1, 500)
    axs[1].set_xticks([0.1, 0.3, 1, 3, 10, 30, 100, 300])
    axs[1].set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100", "300"])
    axs[1].minorticks_off()
    axs[1].set_xlabel("stored model size (KB, log scale)")
    fig.subplots_adjust(hspace=0.2)
    h, lab = axs[0].get_legend_handles_labels()
    order = [2, 0, 1]                                      # the deployed model first
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center",
               bbox_to_anchor=(0.51, 0.04), ncol=3)
    save(fig, "fig_pareto")


def fig_drift():
    d = pd.read_csv(os.path.join(REV, "drift_summary.csv")).set_index(["scenario", "method"])
    scenarios = [("S1 freq-step", "frequency\nstep"), ("S2 load-step", "load\nstep"),
                 ("S3 gradual", "gradual\nramp")]
    methods = [("static", "static model", "#3d3d3d"), ("stream", "µGLAD stream update", BLUE),
               ("re-standard", "re-standardization", "#c9c9c9"), ("refit-250", "periodic full refit", "#929292"),
               ("online k-means", "online k-means", ORANGE)]
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.4))
    w = 0.17
    for ax, col, base, top, fmt in ((axs[0], "auroc", 0.5, 1.02, "{:.3f}"), (axs[1], "fpr", 0.0, 1.0, "{:.2f}")):
        for j, (m, label, color) in enumerate(methods):
            r = d.loc[[(s, m) for s, _ in scenarios]]
            v, e = r[col + "_mean"].values, r[col + "_std"].values
            assert (v + e < top).all() and (v - e > base).all(), "a bar would be cut"
            x = np.arange(3) + (j - 2) * w
            ax.bar(x, v - base, 0.92 * w, bottom=base, color=color, label=label)
            ax.errorbar(x, v, yerr=e, fmt="none", ecolor="#111111", elinewidth=0.8, capsize=1.6)
            if m == "static":              # AUROC labels upright: the bars beside them are taller
                for xi, vi, ei in zip(x, v, e):
                    ax.text(xi, vi + ei + 0.02 * (top - base), fmt.format(vi), ha="center", va="bottom",
                            fontsize=7.5, rotation=90 if col == "auroc" else 0)
        ax.set_xticks(range(3))
        ax.set_xticklabels([lab for _, lab in scenarios])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, 2.52)
        ax.set_ylim(base, top)
    axs[0].set_ylabel("AUROC (0.5 = chance)")
    axs[1].set_ylabel("false-alarm rate")
    fig.subplots_adjust(wspace=0.3)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, columnspacing=1.4, handlelength=1.3)
    save(fig, "fig_drift")


# ---------------------------------------------------------------- seed-0 figures
def fig_roc():
    styles = [("muGLAD int8", "µGLAD int8", dict(color=BLUE, lw=2.0, zorder=5)),
              ("k-means int8 + cal", "k-means int8 + cal", dict(color=ORANGE, lw=1.5, zorder=4)),
              (AE, "autoencoder int8", dict(color=PURPLE, lw=1.5, zorder=4)),
              ("OC-SVM (RBF)", "OC-SVM float32", dict(color="#444444", lw=1.1, ls="--")),
              ("LOF", "LOF float32", dict(color="#777777", lw=1.1, ls=":")),
              ("Isolation Forest", "Isol. Forest float32", dict(color="#9a9a9a", lw=1.1, ls="-."))]
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.6), sharey=True)
    for ax, d, title in zip(axs, ["ai4i", "ecg"], ["AI4I 2020", "MIT-BIH ECG"]):
        S, y = roc_scores(d)
        for m, label, style in styles:
            order = np.argsort(-S[m], kind="stable")
            tpr, fpr = np.cumsum(y[order]) / y.sum(), np.cumsum(1 - y[order]) / (1 - y).sum()
            ax.plot(np.r_[1e-9, np.maximum(fpr, 1e-9)], np.r_[0, tpr], label=label, **style)
        ax.set_xscale("log")
        ax.set_xlim(3e-4, 1)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
        ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
        ax.set_xlabel("false-alarm rate (log scale)")
        ax.set_title(title)
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("detection rate (TPR)")
    fig.subplots_adjust(wspace=0.08)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.51, -0.06), ncol=3, columnspacing=1.4, handlelength=2.2)
    save(fig, "fig_roc")


def fig_nab2():
    d = load_nab("machine_temperature_system_failure")
    score, thr = muglad(d["Xtr"], CFG["cm"], 0)
    s, normal = score(d["Xte"]), d["y"] == 0
    check_row("nab-machine", 0, "muGLAD int8", jitter(s, 0, "muGLAD int8"), d["y"], thr)
    alarm, v, centre = s >= thr, d["v"], d["centre"]
    out, n, lo, hi = outside_training_range(d)
    print(f"  alarms {alarm.sum()}, false {(alarm & normal).sum()}, of these outside the training range "
          f"{(alarm & normal & out).sum()}; normal windows outside {out[normal].mean():.3f}; tau {thr / 64:.4f}")

    def day(k):                                                    # one sample every 5 minutes
        return np.asarray(k) * 5 / 1440
    fig, axs = plt.subplots(2, 1, figsize=(5.4, 3.2), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.7, 1], hspace=0.1))
    for ax in axs:
        for a, b in d["windows"]:
            ax.axvspan(day(a), day(b), color=BAND, lw=0, label="labelled anomaly window")
        ax.axvspan(0, day(n), color="#e3e3e3", lw=0, label="training period")
        ax.grid(axis="x", visible=False)
    axs[0].plot(day(np.arange(len(v))), v, color="#555555", lw=0.5, label="temperature")
    for t in (lo, hi):
        axs[0].axhline(t, color="black", lw=0.9, ls=":", label="range in training")
    axs[0].plot(day(centre[alarm]), v[centre[alarm]], ls="", marker="o", ms=2.8, color=RED, mew=0,
                zorder=4, label="deployed alarm")
    axs[1].plot(day(centre), s / 64, color=BLUE, lw=0.5, label="fused rank $u$")
    axs[1].axhline(thr / 64, color=RED, lw=1.1, ls="--", label=r"threshold $\tau$")
    axs[0].set_ylabel("temperature")
    axs[1].set_ylabel("fused rank $u$")
    axs[1].set_ylim(0, 1.06)
    axs[1].set_xlim(0, day(len(v)))
    axs[1].set_xlabel("time (days)")
    fig.align_ylabels(axs)
    items = {}
    for ax in axs:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            items.setdefault(lab, h)
    order = ["temperature", "range in training", "training period", "labelled anomaly window",
             "deployed alarm", "fused rank $u$", r"threshold $\tau$"]
    fig.legend([items[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.51, 0.0), ncol=4,
               columnspacing=1.2, handlelength=1.6, fontsize=8)
    save(fig, "fig_nab2")


def fig_ecg2():
    """Trace: results/cache/mitdb213_strip.csv, read back from the vector path of the first
    version of this figure, because record 213 itself is not stored with the project."""
    import medical_data as MD
    from common import load_ecg
    Xtr, Xte, y, _ = load_ecg(seed=0)
    score, thr = muglad(Xtr, CFG["ecg"], 0)
    check_row("ecg", 0, "muGLAD int8", jitter(score(Xte), 0, "muGLAD int8"), y, thr)
    b = pd.read_csv(os.path.join(CACHE, "mitdb_beats.csv"), dtype={"record": str})
    b = b[b.record == "213"].replace([np.inf, -np.inf], np.nan).dropna(subset=MD.FEATS).reset_index(drop=True)
    t = np.r_[0, np.cumsum(b.rr_pre.values[1:])] + 1.708           # seconds from the record start
    w = (t >= 1042) & (t < 1056)
    t, sym, u = t[w], b.symbol.values[w], score(b.loc[w, MD.FEATS].values) / 64
    ectopic, alarm = ~np.isin(sym, list(MD.NORMAL_SYM)), u >= thr / 64
    print("  strip:", ", ".join(f"{name} {k.sum()} (alarm {(alarm & k).sum()})" for name, k in
                                (("V", sym == "V"), ("F", sym == "F"), ("normal", ~ectopic))), f"tau {thr / 64:.4f}")
    e = pd.read_csv(os.path.join(REV, "mitdb213_strip.csv"), comment="#")
    fig, axs = plt.subplots(2, 1, figsize=(5.4, 3.0), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.1))
    for ax in axs:
        for x in t[ectopic]:
            ax.axvspan(x - 0.17, x + 0.17, color=BAND, lw=0)
        ax.grid(axis="x", visible=False)
    axs[0].plot(e["sample"] / 360, e.mV, color=INK, lw=0.8)
    for x, c in zip(t[ectopic], sym[ectopic]):
        axs[0].text(x, 3.12, c, ha="center", va="bottom", fontsize=8)
    axs[0].set_ylim(-2.3, 3.9)
    axs[0].set_ylabel("ECG (mV)")
    axs[1].axhline(thr / 64, color=RED, lw=1.1, ls="--", label=r"threshold $\tau$")
    axs[1].plot(t[~ectopic], u[~ectopic], ls="", marker="o", ms=4.5, mfc="white", mec="#7a7a7a",
                label="normal beat, no alarm")
    axs[1].plot(t[ectopic & ~alarm], u[ectopic & ~alarm], ls="", marker="D", ms=4.5, mfc="white", mec=INK,
                label="ectopic beat, no alarm")
    axs[1].plot(t[ectopic & alarm], u[ectopic & alarm], ls="", marker="D", ms=5, color=RED,
                label="ectopic beat, alarm")
    assert not (alarm & ~ectopic).any(), "a normal beat alarms: add it to the plot and the legend"
    axs[1].set_yscale("logit")                                     # spreads the ranks close to 1
    axs[1].set_yticks([0.92, 0.95, 0.98, 0.99, 0.995])
    axs[1].set_yticklabels(["0.92", "0.95", "0.98", "0.99", "0.995"])
    axs[1].minorticks_off()
    axs[1].set_ylim(0.915, 0.9968)
    axs[1].set_ylabel("fused rank $u$")
    axs[1].set_xlim(1042, 1056)
    axs[1].set_xlabel("time in record 213 (s)")
    fig.align_ylabels(axs)
    fig.legend(loc="upper center", bbox_to_anchor=(0.51, 0.0), ncol=2, columnspacing=1.6)
    save(fig, "fig_ecg2")


ALL = [fig_auroc_bars, fig_cd, fig_pareto, fig_drift, fig_roc, fig_nab2, fig_ecg2]

if __name__ == "__main__":
    pick = sys.argv[1:] or [f.__name__ for f in ALL]
    unknown = set(pick) - {f.__name__ for f in ALL}
    assert not unknown, f"no such figure: {unknown}"
    for f in ALL:
        if f.__name__ in pick:
            f()
