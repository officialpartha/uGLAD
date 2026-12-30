"""Write the LaTeX tables of the paper from the CSV files in results/."""
import os
import numpy as np
import pandas as pd

REV = os.path.join("..", "results")
OUT = os.path.join("..", "results", "tables")
os.makedirs(OUT, exist_ok=True)

DS_ORDER = ["synthetic", "ai4i", "nab-machine", "nab-ambient", "cwru", "ecg"]
DS_TEX = {"synthetic": "Synthetic", "ai4i": "AI4I 2020",
          "nab-machine": "NAB machine", "nab-ambient": "NAB ambient",
          "cwru": "CWRU", "ecg": "MIT-BIH ECG"}
METHODS = ["muGLAD int8", "muGLAD float", "k-means int8 + cal",
           "k-means int8 + cal (K=128)", "Tiny autoencoder int8 (tuned)",
           "Tiny autoencoder (tuned, calib.)", "CBLOF (int8, calib.)",
           "Summary LOF (int8, calib.)", "OC-SVM (RBF)", "LOF",
           "Isolation Forest", "Tiny autoencoder int8",
           "CBLOF", "Summary LOF (MiLOF-style)",
           "HBOS", "HBOS (int8, calib.)", "Mahalanobis",
           "PCA reconstruction", "Half-Space Trees",
           "Mahalanobis (int8, calib.)", "PCA (int8, calib.)"]
M_TEX = {"muGLAD int8": "\\mug{} (int8, deployed)",
         "muGLAD float": "\\mug{} (float32)",
         "OC-SVM (RBF)": "OC-SVM, RBF kernel (float32)",
         "LOF": "Local Outlier Factor (float32)",
         "Isolation Forest": "Isolation Forest (float32)",
         "k-means int8 + cal": "k-means distance (int8, calib., $K{=}32$)",
         "k-means int8 + cal (K=128)": "k-means distance (int8, calib., $K{=}128$)",
         "Tiny autoencoder int8": "Tiny autoencoder (int8, $h{=}8$)",
         "Tiny autoencoder int8 (tuned)": "Tiny autoencoder (int8, equal budget)",
         "Tiny autoencoder (tuned, calib.)": "Tiny autoencoder (int8, equal budget, calibrated)",
         "CBLOF (int8, calib.)": "CBLOF (int8, calibrated)",
         "Summary LOF (int8, calib.)": "Summary LOF (int8, calibrated)",
         "CBLOF": "CBLOF (float32)",
         "Summary LOF (MiLOF-style)": "Summary LOF, MiLOF-style (float32)",
         "HBOS": "HBOS (float32)",
         "HBOS (int8, calib.)": "HBOS (int8, calibrated)",
         "Mahalanobis": "Mahalanobis (float32)",
         "PCA reconstruction": "PCA reconstruction (float32)",
         "Half-Space Trees": "Half-Space Trees (float32)",
         "Mahalanobis (int8, calib.)": "Mahalanobis (int8, calibrated)",
         "PCA (int8, calib.)": "PCA (int8, calibrated)"}
DEPLOYED = ["muGLAD int8", "k-means int8 + cal", "k-means int8 + cal (K=128)",
            "Tiny autoencoder int8 (tuned)", "Tiny autoencoder (tuned, calib.)",
            "CBLOF (int8, calib.)", "Summary LOF (int8, calib.)",
            "HBOS (int8, calib.)", "Mahalanobis (int8, calib.)", "PCA (int8, calib.)"]


def w(name, s):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(s)
    print("wrote", name)


s2 = pd.read_csv(os.path.join(REV, "seeds5.csv"))
cw = pd.read_csv(os.path.join(REV, "cwru5.csv"))
cw_rows = []
for _, r in cw.iterrows():
    cw_rows.append(dict(dataset="cwru", seed=r.seed, method=r.method,
                        auroc=r.auroc, aupr=r.aupr,
                        fpr_deploy=np.nan, tpr_at_fpr1=np.nan, tpr_at_fpr5=np.nan,
                        kb=np.nan, macs=np.nan, extra=""))
s2 = pd.concat([s2, pd.DataFrame(cw_rows)], ignore_index=True)
# the muGLAD int8 rows for CWRU are without tie-break; the CWRU table has a separate row
agg = s2.groupby(["dataset", "method"]).agg(
    m=("auroc", "mean"), s=("auroc", "std"),
    am=("aupr", "mean"), astd=("aupr", "std"),
    fm=("fpr_deploy", "mean"), km=("kb", "mean"), macm=("macs", "mean"),
    t1=("tpr_at_fpr1", "mean"), t5=("tpr_at_fpr5", "mean"))

# ------------------------------------------------- T1 AUROC / T2 AUPR
for col_m, col_s, fname, prec in [("m", "s", "tab_auroc.tex", 3),
                                  ("am", "astd", "tab_aupr.tex", 3)]:
    body = []
    for meth in METHODS:
        if (DS_ORDER[0], meth) not in agg.index:
            continue
        cells = []
        for dsn in DS_ORDER:
            if (dsn, meth) not in agg.index:
                cells.append("--")
                continue
            r = agg.loc[(dsn, meth)]
            txt = f"{r[col_m]:.{prec}f}"
            if r[col_s] == r[col_s] and r[col_s] > 0:
                txt += f"\\,\\scriptsize$\\pm${r[col_s]:.{prec}f}"
            if meth in DEPLOYED and dsn != "synthetic":
                col_vals = [agg.loc[(dsn, mm), col_m] for mm in DEPLOYED
                            if (dsn, mm) in agg.index]
                if r[col_m] == max(col_vals):
                    txt = "\\textbf{" + txt + "}"
            cells.append(txt)
        body.append(M_TEX[meth] + " & " + " & ".join(cells) + " \\\\")
    hdr = " & ".join(DS_TEX[d] for d in DS_ORDER)
    tex = ("\\begin{tabular}{lcccccc}\n\\toprule\nMethod & " + hdr + " \\\\\n\\midrule\n"
           + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
    w(fname, tex)

# ------------------------------------------------- T3 FPR/TPR audit (all methods)
cal_meths = ["muGLAD int8", "muGLAD int8 (cross-fitted cal)", "muGLAD float",
             "OC-SVM (RBF)", "LOF", "Isolation Forest",
             "k-means int8 + cal", "k-means int8 + cal (K=128)",
             "Tiny autoencoder int8 (tuned)", "Tiny autoencoder (tuned, calib.)",
             "CBLOF (int8, calib.)", "Summary LOF (int8, calib.)",
             "HBOS (int8, calib.)", "Mahalanobis", "PCA reconstruction",
             "Half-Space Trees", "Mahalanobis (int8, calib.)", "PCA (int8, calib.)"]
cal = pd.read_csv(os.path.join(REV, "calibration.csv"))
m_tex2 = dict(M_TEX)
m_tex2["muGLAD int8 (cross-fitted cal)"] = "\\mug{} (int8), cross-fitted calib."
def _g2(v, pr=2):
    return f"{v:.{pr}f}" if v == v else "--"

FPR_SETS = [d for d in DS_ORDER if d != "cwru"]      # not defined on the CWRU folds
body = []
for meth in cal_meths:
    fd, tt = [], []
    for dsn in FPR_SETS:
        if meth == "muGLAD int8 (cross-fitted cal)":
            r = cal[(cal.dataset == dsn) & (cal.method == meth)]
            fd.append(f"{r.fpr_deploy.iloc[0]:.2f}" if len(r) else "--")
            src = s2[(s2.dataset == dsn) & (s2.method == "muGLAD int8")]
        else:
            src = s2[(s2.dataset == dsn) & (s2.method == meth)]
            fd.append(_g2(src.fpr_deploy.mean()) if len(src) else "--")
        tt.append(f"{_g2(src.tpr_at_fpr1.mean())}/{_g2(src.tpr_at_fpr5.mean())}"
                  if len(src) else "--")
    body.append(m_tex2.get(meth, meth) + " & " + " & ".join(fd) + " & "
                + " & ".join(tt) + " \\\\")
tex = ("\\begin{tabular}{lccccc|ccccc}\n\\toprule\n"
       " & \\multicolumn{5}{c|}{achieved FPR at the nominal 1\\% threshold} & "
       "\\multicolumn{5}{c}{TPR at matched 1\\% / 5\\% FPR} \\\\\n"
       "Method & " + " & ".join(DS_TEX[d] for d in FPR_SETS) + " & "
       + " & ".join(DS_TEX[d] for d in FPR_SETS) + " \\\\\n\\midrule\n"
       + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
w("tab_fpr.tex", tex)

# ------------------------------------------------- T4 size & MACs (corrected)
body = []
for meth in METHODS:
    if (DS_ORDER[0], meth) not in agg.index:
        continue
    kb, mc = [], []
    for dsn in DS_ORDER:
        if (dsn, meth) not in agg.index:
            kb.append("--"); mc.append("--")
            continue
        r = agg.loc[(dsn, meth)]
        kb.append(f"{r.km:.2f}" if r.km == r.km else "--")
        mc.append(f"{int(r.macm)}" if r.macm == r.macm else "--")
    body.append(M_TEX[meth] + " & " + " & ".join(kb) + " & " + " & ".join(mc) + " \\\\")
tex = ("\\begin{tabular}{lcccccc|cccccc}\n\\toprule\n"
       " & \\multicolumn{6}{c|}{model size (KB)} & \\multicolumn{6}{c}{MACs per score} \\\\\n"
       "Method & " + " & ".join(DS_TEX[d] for d in DS_ORDER) + " & "
       + " & ".join(DS_TEX[d] for d in DS_ORDER) + " \\\\\n\\midrule\n"
       + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
w("tab_size.tex", tex)

# ------------------------------------------------- T5 ablation (5 seeds)
ab = pd.read_csv(os.path.join(REV, "ablation5.csv"))
piv = ab.pivot_table(index="dataset", columns="method", values="auroc")
name_map = {"synthetic": "Synthetic", "ai4i": "AI4I 2020", "nab-machine": "NAB machine",
            "nab-ambient": "NAB ambient", "ecg": "MIT-BIH ECG", "cwru(load0)": "CWRU (0 hp fold)"}
body = []
for dsn in ["synthetic", "ai4i", "nab-machine", "nab-ambient", "ecg", "cwru(load0)"]:
    r = piv.loc[dsn]
    def g(c):
        return f"{r[c]:.3f}" if c in r and r[c] == r[c] else "--"
    body.append(f"{name_map[dsn]} & {g('global')} & {g('local')} & {g('max')} & "
                f"{g('mean')} & {g('local (weighted)')} & {g('max + tie-break')} \\\\")
tex = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
       "Dataset & global & local & fused (max) & fused (mean) & local, weighted & max + tie-break \\\\\n"
       "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
w("tab_ablation.tex", tex)

# ------------------------------------------------- T6 drift (3 seeds, labelled)
dr = pd.read_csv(os.path.join(REV, "drift_summary.csv")).reset_index()
scen = ["S1 freq-step", "S2 load-step", "S3 gradual"]
meths = ["static", "stream", "re-standard", "refit-250", "online k-means"]
m_tex3 = {"static": "static model (no adaptation)",
          "stream": "\\mug{} stream update",
          "re-standard": "running re-standardization",
          "refit-250": "periodic full refit (on host)",
          "online k-means": "online k-means distance"}
body = []
for meth in meths:
    cells = []
    for s_ in scen:
        r = dr[(dr.scenario == s_) & (dr.method == meth)].iloc[0]
        cells.append(f"{r.auroc_mean:.3f}\\,\\scriptsize$\\pm${r.auroc_std:.3f} ({r.fpr_mean:.2f})")
    if meth == "stream":
        cells = ["\\textbf{" + c + "}" for c in cells]
    body.append(m_tex3[meth] + " & " + " & ".join(cells) + " \\\\")
tex = ("\\begin{tabular}{lccc}\n\\toprule\n"
       "Method & frequency step & load step & gradual ramp \\\\\n"
       "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
w("tab_drift.tex", tex)

# ------------------------------------------------- T7 CWRU per fold (5 seeds)
piv = cw.pivot_table(index="method", columns="load", values="auroc")
pivs = cw.pivot_table(index="method", columns="load", values="auroc", aggfunc="std")
order = ["muGLAD int8", "muGLAD int8 + tie-break", "k-means int8 + cal",
         "k-means int8 + cal + tie-break",
         "k-means int8 + cal (K=128)", "Tiny autoencoder int8 (tuned)",
         "Tiny autoencoder (tuned, calib.)", "CBLOF (int8, calib.)",
         "CBLOF (int8, calib.) + tie-break",
         "OC-SVM (RBF, float)", "LOF (float)"]
m_tex4 = {"muGLAD int8": "\\mug{} (int8, deployed)",
          "muGLAD int8 + tie-break": "\\mug{} (int8) + top-bucket tie-break",
          "k-means int8 + cal": "k-means distance (int8, calib., $K{=}32$)",
          "k-means int8 + cal + tie-break": "k-means distance (int8, calib., $K{=}32$) + tie-break",
          "k-means int8 + cal (K=128)": "k-means distance (int8, calib., $K{=}128$)",
          "CBLOF (int8, calib.) + tie-break": "CBLOF (int8, calibrated) + tie-break",
          "Tiny autoencoder int8 (tuned)": "Tiny autoencoder (int8, equal budget)",
          "Tiny autoencoder (tuned, calib.)": "Tiny autoencoder (int8, equal budget, calibrated)",
          "CBLOF (int8, calib.)": "CBLOF (int8, calibrated)",
          "OC-SVM (RBF, float)": "OC-SVM, RBF kernel (float32)",
          "LOF (float)": "Local Outlier Factor (float32)"}
body = []
for meth in order:
    if meth not in piv.index:
        continue
    cells = []
    for L in [0, 1, 2, 3]:
        v, sd = piv.loc[meth, L], pivs.loc[meth, L]
        txt = f"{v:.3f}"
        if sd == sd and sd > 0:
            txt += f"\\,\\scriptsize$\\pm${sd:.3f}"
        cells.append(txt)
    body.append(m_tex4[meth] + " & " + " & ".join(cells) + " \\\\")
tex = ("\\begin{tabular}{lcccc}\n\\toprule\n"
       "Method & 0 hp (extrapolation) & 1 hp & 2 hp & 3 hp (extrapolation) \\\\\n"
       "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
w("tab_cwru.tex", tex)

# ------------------------------------------------- T8 ECG (5 seeds incl VEB/SVEB)
e = s2[s2.dataset == "ecg"]
agg_e = e.groupby("method").agg(m=("auroc", "mean"), s=("auroc", "std"),
                                veb=("veb_auroc", "mean"), sveb=("sveb_auroc", "mean"),
                                fm=("fpr_deploy", "mean"), km=("kb", "mean"))
body = []
for meth in ["muGLAD int8", "muGLAD float", "OC-SVM (RBF)", "LOF", "Isolation Forest",
             "k-means int8 + cal", "k-means int8 + cal (K=128)",
             "Tiny autoencoder int8 (tuned)", "Tiny autoencoder (tuned, calib.)",
             "CBLOF (int8, calib.)", "Summary LOF (int8, calib.)"]:
    r = agg_e.loc[meth]
    def g(c, pr=3):
        return f"{r[c]:.{pr}f}" if r[c] == r[c] else "--"
    body.append(f"{M_TEX[meth]} & {g('m')} & {g('veb')} & {g('sveb')} & "
                f"{g('fm', 3)} & {r.km:.2f} \\\\")
med = pd.read_csv(os.path.join(REV, "ecg22_per_record.csv"))
qual = med.dropna(subset=["auroc"])
extra = ("\\mug{} (int8), per-record median, the 15 test patients meeting the "
         f"reporting rule & {qual.auroc.median():.3f} & {qual.veb_auroc.median():.3f} & -- & -- & 3.04 \\\\")
tex = ("\\begin{tabular}{lccccc}\n\\toprule\n"
       "Method & AUROC & VEB AUROC & SVEB AUROC & FPR at 1\\% thr. & KB \\\\\n"
       "\\midrule\n" + "\n".join(body) + "\n\\midrule\n" + extra +
       "\n\\bottomrule\n\\end{tabular}\n")
w("tab_ecg.tex", tex)

# ------------------------------------------------- T9 paired tests (three panels side by side)
pt = pd.read_csv(os.path.join(REV, "paired_tests5.csv"))
rows = []
for _, r in pt.iterrows():
    star = "$^{**}$" if r.p_holm < 0.01 else ("$^{*}$" if r.p_holm < 0.05 else "")
    rows.append((DS_TEX[r.dataset], M_TEX.get(r.muGLAD_vs, r.muGLAD_vs),
                 f"{r['diff']:+.3f}{star}", f"{r.p_holm:.3f}"))
assert len(rows) == 45
def cell(rc):
    d, m, df_, p = rc
    return f"{d} & {m} & {df_} & {p} "
panels = [rows[0:15], rows[15:30], rows[30:45]]
head = ("Dataset & \\mug{} int8 versus & $\\Delta$AUROC & Holm $p$")
tex = ("\\begin{tabular}{llcc||llcc||llcc}\n\\toprule\n"
       + " & ".join([head] * 3) + " \\\\\n\\midrule\n")
for i in range(15):
    tex += " & ".join(cell(panels[j][i]) for j in range(3)) + " \\\\\n"
tex += "\\bottomrule\n\\end{tabular}\n"
w("tab_paired.tex", tex)

# ------------------------------------------------- T10 CWRU adaptation (int spec, 5 seeds, gate on/off)
ad = pd.read_csv(os.path.join(REV, "cwru_adapt_int.csv"))
ag = pd.read_csv(os.path.join(REV, "cwru_adapt_gated.csv"))
gc = ad[ad.contam == 0].groupby(["load"]).agg(
    fm=("static_fpr", "mean"), am=("static_auroc", "mean"),
    f2=("fpr", "mean"), f2s=("fpr", "std"), tm=("tpr", "mean"),
    a2=("auroc", "mean"), a2s=("auroc", "std"),
    na=("n_adapt", "first"), ne=("n_eval_normal", "first"))
gg = ag[(ag.gate == 2) & (ag.contam == 0)].groupby(["load"]).agg(
    gf=("fpr", "mean"), gtm=("tpr", "mean"), gam=("auroc", "mean"))
body = []
for L, lab in [(0, "trained on 3 hp, moved to 0 hp"), (3, "trained on 0 hp, moved to 3 hp")]:
    r = gc.loc[L]
    g = gg.loc[L]
    body.append(f"{lab} ({int(r['na'])} adapt / {int(r['ne'])} eval) & "
                f"{r.fm:.2f} FPR, {r.am:.3f} AUROC & "
                f"{r.f2:.2f}\\,\\scriptsize$\\pm${r.f2s:.2f} FPR, {r.tm:.2f} TPR, "
                f"{r.a2:.3f}\\,\\scriptsize$\\pm${r.a2s:.3f} AUROC & "
                f"{g.gf:.2f} FPR, {g.gtm:.2f} TPR, {g.gam:.3f} AUROC \\\\")
tex = ("\\begin{tabular}{llll}\n\\toprule\n"
       "Setting & static model & update, no gate & update, alarm gate on \\\\\n"
       "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
w("tab_cwru_adapt.tex", tex)

# contamination sensitivity, gate off vs gate on
gm = ad[ad.contam > 0].groupby(["load", "contam"]).agg(
    fm=("fpr", "mean"), tm=("tpr", "mean"), am=("auroc", "mean"))
gm3 = ag[(ag.gate == 2) & (ag.contam > 0)].groupby(["load", "contam"]).agg(
    fm=("fpr", "mean"), tm=("tpr", "mean"), am=("auroc", "mean"), asd=("auroc", "std"))
lines = []
for L, lab in [(0, "0 hp"), (3, "3 hp")]:
    row = [lab]
    for c in [0.0, 0.02, 0.05, 0.10]:
        if c == 0.0:
            r = gc.loc[L]
            row.append(f"{r.a2:.3f} / {r.tm:.2f} / {r.f2:.2f}")
        else:
            r = gm.loc[(L, c)]
            row.append(f"{r.am:.3f} / {r.tm:.2f} / {r.fm:.2f}")
    lines.append(" & ".join(row) + " \\\\")
lines.append("\\midrule")
for L, lab in [(0, "0 hp, gate on"), (3, "3 hp, gate on")]:
    row = [lab]
    for c in [0.0, 0.02, 0.05, 0.10]:
        if c == 0.0:
            r = gg.loc[L]
            row.append(f"{r.gam:.3f} / {r.gtm:.2f} / {r.gf:.2f}")
        else:
            r = gm3.loc[(L, c)]
            row.append(f"{r.am:.3f} / {r.tm:.2f} / {r.fm:.2f}")
    lines.append(" & ".join(row) + " \\\\")
tex = ("\\begin{tabular}{lcccc}\n\\toprule\n"
       "New load & clean & 2\\% faults & 5\\% faults & 10\\% faults \\\\\n"
       "\\midrule\n" + "\n".join(lines) +
       "\n\\bottomrule\n\\end{tabular}\n")
w("tab_contam.tex", tex)

print("all tables written")
