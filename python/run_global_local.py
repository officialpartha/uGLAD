"""Controlled global-versus-local experiment.

Tests the claim that the global branch specialises in magnitude deviations
and the local branch in contextual ones. From each condition-monitoring set
it builds two controlled anomaly sets out of test NORMAL windows only:

  LEVEL SHIFT: every feature shifted by 4 training standard deviations
               (out-of-range magnitude deviation).
  SIGN FLIP:   one feature negated (the value stays in the training range,
               the correlation structure is broken).

Each branch is scored alone (tb_composite tie-broken bucket) and fused,
as AUROC of constructed anomalies vs untouched normal windows. 5 seeds.
Finding (see the paper): both branches detect the level shift (the global
branch is stronger on the synthetic set); both are near chance on the sign
flip. The branches are redundant views, not specialised detectors.
Output: results/global_local.csv and tables/tab_gvl.tex.
"""
import numpy as np
import pandas as pd

import uglad as U
from common import load_all_cm, auroc, tb_composite

SEEDS = [0, 1, 2, 3, 4]
CFG = {"synthetic": dict(D=32, K=32, nu=0.05),
       "ai4i": dict(D=32, K=32, nu=0.05),
       "nab-machine": dict(D=32, K=32, nu=0.05)}


def branch_scores(q, X, refG, refL):
    Xq = q._q(X)
    uG, uL = q.branch_scores(X)
    sG = q._score_global_int(Xq)
    sL = q._score_local_int(Xq)
    return tb_composite(uG, sG, refG), tb_composite(uL, sL, refL)


def run(dsname, Xtr, Xte, seed, rng):
    m = U.UGLAD(**CFG[dsname], seed=seed).fit(Xtr)
    q = U.UGLADQuant(m)
    Xq_tr = q._q(Xtr)
    refG = q._score_global_int(Xq_tr)
    refL = q._score_local_int(Xq_tr)

    sd = Xtr.std(0) + 1e-12
    n = min(400, len(Xte) // 2)
    idx = rng.permutation(len(Xte))
    nrm = Xte[idx[:n]]

    # global: level shift of 4 sd on every feature
    glob = nrm + 4.0 * sd

    # contextual: negate one feature (in-range value, broken correlation)
    loc = nrm.copy()
    loc[:, 0] = -loc[:, 0]

    rows = []
    for tag, Xa in [("level shift (out of range)", glob), ("sign flip (in range)", loc)]:
        sG_a, sL_a = branch_scores(q, Xa, refG, refL)
        sG_n, sL_n = branch_scores(q, nrm, refG, refL)
        fus_a = np.maximum(sG_a, sL_a)
        fus_n = np.maximum(sG_n, sL_n)
        rows.append(dict(dataset=dsname, kind=tag, seed=seed,
                         auroc_global=round(auroc(np.r_[sG_a, sG_n],
                                                  np.r_[np.ones(len(sG_a)), np.zeros(len(sG_n))]), 4),
                         auroc_local=round(auroc(np.r_[sL_a, sL_n], np.r_[np.ones(len(sL_a)), np.zeros(len(sL_n))]), 4),
                         auroc_fused=round(auroc(np.r_[fus_a, fus_n], np.r_[np.ones(len(fus_a)), np.zeros(len(fus_n))]), 4)))
    return rows


def main():
    data = load_all_cm()
    out = []
    for dsname in CFG:
        Xtr, Xte, _ = data[dsname]
        for seed in SEEDS:
            rng = np.random.default_rng(100 * seed + 7)
            out += run(dsname, Xtr, Xte, seed, rng)
            print(dsname, seed, "done")
    df = pd.DataFrame(out)
    df.to_csv("../results/global_local.csv", index=False)
    g = df.groupby(["dataset", "kind"]).mean(numeric_only=True).round(3)
    s = df.groupby(["dataset", "kind"]).std(numeric_only=True).round(3)
    lines = []
    for (ds, kind) in g.index:
        r, z = g.loc[(ds, kind)], s.loc[(ds, kind)]

        def cell(c):
            return f"{r[c]:.3f}\\,\\scriptsize$\\pm${z[c]:.3f}"
        lines.append(f"{ds} & {kind} & {cell('auroc_global')} & {cell('auroc_local')} & {cell('auroc_fused')} \\\\")
    tex = ("\\begin{tabular}{llccc}\n\\toprule\n"
           "Dataset & constructed anomaly set & global branch & local branch & fused \\\\\n"
           "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open("../results/tables/tab_gvl.tex", "w").write(tex)
    print(g.to_string())


if __name__ == "__main__":
    main()
