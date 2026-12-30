"""Download the CWRU bearing records and build the feature table.

40 records at 12 kHz (drive end): normal, inner race, ball and outer race (3:00)
at 0.007 / 0.014 / 0.021 inch, each at 4 motor loads. 16 features per window
(2048 samples, hop 1024). The raw .mat files are deleted afterwards.
Writes results/cwru_features.csv, and does nothing if that file already exists.
"""
import os
import shutil
import tempfile
import urllib.request

import numpy as np
import pandas as pd
from scipy.io import loadmat

from uglad import window_features

FS, WIN, HOP, NBANDS, FMAX = 12000, 2048, 1024, 10, 3000
BASE = "https://engineering.case.edu/sites/default/files/"
TMP = os.path.join(tempfile.gettempdir(), "cwru")
RECORDS = {
    97: ("normal", 0.0, 0), 98: ("normal", 0.0, 1), 99: ("normal", 0.0, 2), 100: ("normal", 0.0, 3),
    105: ("IR", 0.007, 0), 106: ("IR", 0.007, 1), 107: ("IR", 0.007, 2), 108: ("IR", 0.007, 3),
    118: ("B", 0.007, 0), 119: ("B", 0.007, 1), 120: ("B", 0.007, 2), 121: ("B", 0.007, 3),
    130: ("OR", 0.007, 0), 131: ("OR", 0.007, 1), 132: ("OR", 0.007, 2), 133: ("OR", 0.007, 3),
    169: ("IR", 0.014, 0), 170: ("IR", 0.014, 1), 171: ("IR", 0.014, 2), 172: ("IR", 0.014, 3),
    185: ("B", 0.014, 0), 186: ("B", 0.014, 1), 187: ("B", 0.014, 2), 188: ("B", 0.014, 3),
    197: ("OR", 0.014, 0), 198: ("OR", 0.014, 1), 199: ("OR", 0.014, 2), 200: ("OR", 0.014, 3),
    209: ("IR", 0.021, 0), 210: ("IR", 0.021, 1), 211: ("IR", 0.021, 2), 212: ("IR", 0.021, 3),
    222: ("B", 0.021, 0), 223: ("B", 0.021, 1), 224: ("B", 0.021, 2), 226: ("B", 0.021, 3),
    234: ("OR", 0.021, 0), 235: ("OR", 0.021, 1), 236: ("OR", 0.021, 2), 237: ("OR", 0.021, 3),
}

FEAT_COLS = [f"f{i}" for i in range(16)]


def record_features(path):
    mat = loadmat(path)
    key = [k for k in mat.keys() if k.endswith("_DE_time")][0]
    sig = mat[key].ravel().astype(float)
    rows = []
    for s in range(0, len(sig) - WIN + 1, HOP):
        rows.append(window_features(sig[s:s + WIN], FS, n_bands=NBANDS, fmax=FMAX))
    return np.array(rows)


def build_feature_table():
    out = os.path.join("..", "results", "cwru_features.csv")
    if os.path.exists(out):
        return pd.read_csv(out)
    os.makedirs(TMP, exist_ok=True)
    parts = []
    for i, (rid, (kind, dia, load)) in enumerate(sorted(RECORDS.items())):
        p = os.path.join(TMP, f"{rid}.mat")
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE + f"{rid}.mat", p)
        F = record_features(p)
        os.remove(p)
        parts.append(pd.DataFrame(F, columns=FEAT_COLS).assign(
            record=rid, kind=kind, diameter=dia, load=load,
            label=0 if kind == "normal" else 1))
        print(f"  {i+1}/{len(RECORDS)} record {rid} ({kind}, {dia}\", {load} hp): "
              f"{len(F)} windows")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out, index=False)
    shutil.rmtree(TMP, ignore_errors=True)
    print("raw files deleted; features kept:", out)
    return df


if __name__ == "__main__":
    df = build_feature_table()
    print(df.groupby(["kind", "load"]).size().to_string())
