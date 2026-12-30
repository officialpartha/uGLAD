"""Per-record AUROC for the 22 test patients of MIT-BIH, deployed int8 model, seed 0.

Records with fewer than 5 ectopic or 20 normal beats are listed without an AUROC.
Writes results/ecg22_per_record.csv
"""
import os
import numpy as np
import pandas as pd

import uglad as U
import medical_data as MD

RES = os.path.join("..", "results")

Xtr, Xte, yte, meta = MD.mitdb_split(seed=0)
m = U.UGLAD(D=64, K=64, nu=0.02, k_p=8, k_q=5).fit(Xtr)
q = U.UGLADQuant(m)
s_tr_q = q.score(Xtr)
thr = np.quantile(s_tr_q, 0.99)
overall = U.auroc(q.score(Xte), yte)
print(f"pooled test AUROC {overall:.4f} (n={len(yte)}, anom={int(yte.sum())})")

# per-record table
beats = pd.read_csv(os.path.join("..", "results", "cache", "mitdb_beats.csv"),
                    dtype={"record": str})
beats = beats.replace([np.inf, -np.inf], np.nan).dropna(subset=MD.FEATS)
DS1 = [str(r) for r in MD.DS1]
test_recs = sorted(set(beats.record) - set(DS1), key=lambda r: int(r))
VEB = set("VEF")
SVEB = set("AaSJ")
rows = []
for rec in test_recs:
    g = beats[beats.record == rec]
    if len(g) == 0:
        continue
    X = g[MD.FEATS].values
    y = g.label.values.astype(int)
    sym = g.symbol.values
    n_an, n_no = int(y.sum()), int((1 - y).sum())
    au = U.auroc(q.score(X), y) if (n_an >= 5 and n_no >= 20) else np.nan
    mv = np.isin(sym, list(VEB))
    au_v = (U.auroc(q.score(X[mv]), np.ones(mv.sum())) if False else
            (U.auroc(np.r_[q.score(X[~mv & (y == 0)]), q.score(X[mv])],
                     np.r_[np.zeros((~mv & (y == 0)).sum()), np.ones(mv.sum())])
             if (mv & (y == 1)).sum() >= 5 and (~mv & (y == 0)).sum() >= 20 else np.nan))
    rows.append(dict(record=int(rec), beats=len(g), ectopic=n_an, normal=n_no,
                     auroc=round(au, 4) if au == au else np.nan,
                     veb_auroc=round(au_v, 4) if au_v == au_v else np.nan,
                     alarm_rate=float((q.score(X) >= thr).mean())))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "ecg22_per_record.csv"), index=False)
qual = df.dropna(subset=["auroc"])
pd.set_option("display.width", 200)
print(df.to_string(index=False))
print(f"\nrecords qualifying (>=5 ectopic, >=20 normal): {len(qual)} of {len(df)}")
print(f"median per-record AUROC (qualifying): {qual.auroc.median():.4f}")
print(f"median VEB AUROC (qualifying): {qual.veb_auroc.median():.4f}")
