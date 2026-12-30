"""MIT-BIH Arrhythmia dataset for muGLAD medical experiments.

One-class protocol: train on normal beats only (DS1 records), test on held-out
patients (DS2) with normal beats as negatives and ectopic beats (PVC, SVEB,
fusion) as anomalies. Feature extraction per heartbeat follows the standard
morphology + RR-interval idea of de Chazal et al. (IEEE TBME 2004).
"""
import os

import numpy as np
import pandas as pd
try:
    import wfdb          # only needed to download the records
except ImportError:
    wfdb = None
from scipy.stats import kurtosis, skew

CACHE = os.path.join(os.path.dirname(__file__), "..", "results", "cache")
os.makedirs(CACHE, exist_ok=True)

# standard inter-patient partition (de Chazal et al. 2004)
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
PACED = [102, 104, 107, 217]

NORMAL_SYM = set("NLR ej")          # AAMI 'N' class
ANOM_SYM = set("AaJSEVF")           # AAMI 'S', 'V', 'F' classes

FEATS = ["rr_pre", "rr_post", "rr_ratio", "r_amp", "q_amp", "s_amp",
         "qrs_width", "t_amp", "st_mean", "rms", "std", "skew", "kurt"]
D = len(FEATS)


def _beats_of_record(rec, keep=None):
    """Extract one feature row per annotated beat of record `rec` (e.g. '100')."""
    sig = wfdb.rdrecord(rec, pn_dir="mitdb").p_signal[:, 0].astype(float)  # lead MLII
    ann = wfdb.rdann(rec, "atr", pn_dir="mitdb")
    fs = rec.fs if hasattr(rec, "fs") else 360
    # baseline wander removal: subtract 1 s moving median
    med = pd.Series(sig).rolling(361, center=True, min_periods=1).median().values
    sig = sig - med
    S = ann.sample
    sym = ann.symbol
    rows = []
    syms = []
    for i, (s, a) in enumerate(zip(S, sym)):
        if keep is not None and a not in keep:
            continue
        a_, b_ = s - 90, s + 250                      # beat support window
        if a_ < 0 or b_ >= len(sig):
            continue
        seg = sig[a_:b_]
        # rhythm features from accepted neighbours
        prev = next((S[j] for j in range(i - 1, -1, -1)
                     if sym[j] in NORMAL_SYM or sym[j] in ANOM_SYM), None)
        nxt = next((S[j] for j in range(i + 1, len(S))
                    if sym[j] in NORMAL_SYM or sym[j] in ANOM_SYM), None)
        rr_pre = (s - prev) / fs if prev is not None else np.nan
        rr_post = (nxt - s) / fs if nxt is not None else np.nan
        r_amp = seg.max()
        q_amp = seg[s - 60 - a_: s - a_].min() if s - 60 >= a_ else seg.min()
        s_amp = seg[s - a_: s + 80 - a_].min()
        lo, hi = max(s - 80 - a_, 0), min(s + 80 - a_, len(seg))
        above = np.where(np.abs(seg[lo:hi]) > 0.4 * r_amp)[0]
        qrs_width = (above[-1] - above[0]) / fs * 1000 if len(above) else np.nan
        t_amp = seg[s + 120 - a_: min(s + 240 - a_, len(seg))].max()
        st_mean = seg[s + 40 - a_: s + 100 - a_].mean()
        rows.append([rr_pre, rr_post, rr_pre / rr_post if rr_post else np.nan,
                     r_amp, q_amp, s_amp, qrs_width, t_amp, st_mean,
                     np.sqrt(np.mean(seg ** 2)), seg.std(),
                     skew(seg), kurtosis(seg, fisher=False)])
        syms.append(a)
    df = pd.DataFrame(rows, columns=FEATS)
    df["symbol"] = syms
    df["record"] = rec
    return df


def _safe_beats(r, keep):
    try:
        return _beats_of_record(r, keep=keep)
    except Exception as e:
        print(f"  {r}: skipped ({str(e)[:60]})")
        return None


def load_mitdb(force=False):
    """Feature table for all usable records, cached to disk."""
    out = os.path.join(CACHE, "mitdb_beats.csv")
    if os.path.exists(out) and not force:
        df = pd.read_csv(out, dtype={"record": str})
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS).reset_index(drop=True)
        return df
    keep = NORMAL_SYM | ANOM_SYM
    recs = [str(r) for r in range(100, 235) if int(r) not in PACED]
    from concurrent.futures import ThreadPoolExecutor
    all_dfs = []
    with ThreadPoolExecutor(8) as ex:
        for r, df in zip(recs, ex.map(lambda rr: _safe_beats(rr, keep), recs)):
            if df is not None:
                all_dfs.append(df)
                print(f"  {r}: {len(df)} beats")
    full = pd.concat(all_dfs, ignore_index=True)
    full = full.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS).reset_index(drop=True)
    y = (~full.symbol.isin(NORMAL_SYM)).astype(int)
    full.insert(0, "label", y)
    full.to_csv(out, index=False)
    return full


def mitdb_split(n_train_normals=6000, test_normal_cap=8000, seed=0):
    """Patient-wise split: DS1 normals -> train; DS2 (all other records) -> test."""
    df = load_mitdb()
    train_recs = [str(r) for r in DS1]
    is_train_rec = df.record.isin(train_recs)
    rng = np.random.default_rng(seed)
    tr = df[is_train_rec & (df.label == 0)]
    tr = tr.iloc[rng.choice(len(tr), min(n_train_normals, len(tr)), replace=False)]
    te_all = df[~is_train_rec]
    te_n = te_all[te_all.label == 0]
    if len(te_n) > test_normal_cap:
        te_n = te_n.iloc[rng.choice(len(te_n), test_normal_cap, replace=False)]
    te_a = te_all[te_all.label == 1]
    Xtr = tr[FEATS].values
    Xte = np.vstack([te_n[FEATS].values, te_a[FEATS].values])
    yte = np.r_[np.zeros(len(te_n), int), np.ones(len(te_a), int)]
    meta = {"n_train": len(Xtr), "n_test": len(Xte),
            "n_anom": int(yte.sum()),
            "anom_breakdown": te_a.symbol.value_counts().to_dict(),
            "records_train": sorted(set(tr.record.astype(int))),
            "records_test": sorted(set(te_a.record.astype(int)) | set(te_n.record.astype(int))),
            "test_symbols": list(te_n.symbol) + list(te_a.symbol),
            "test_records": list(te_n.record) + list(te_a.record)}
    return Xtr, Xte, yte, meta


def beat_strips():
    """Three example beats (normal, PVC, SVEB) with raw signal for figures."""
    rec = wfdb.rdrecord("201", pn_dir="mitdb").p_signal[:, 0].astype(float)
    ann = wfdb.rdann("201", "atr", pn_dir="mitdb")
    med = pd.Series(rec).rolling(361, center=True, min_periods=1).median().values
    rec = rec - med
    out = {}
    want = {"N": None, "V": None, "A": None}
    for s, a in zip(ann.sample, ann.symbol):
        if a in want and want[a] is None and s > 400 and s < len(rec) - 300:
            out[a] = rec[s - 90:s + 250]
    return out
