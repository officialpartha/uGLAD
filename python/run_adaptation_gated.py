"""Same experiment as run_adaptation.py, with the alarm gate.

The device has no labels, so the gate is the model's own alarm: a window whose
fused score (initial tables) lands in the top bucket is treated as a possible fault.
Writes results/cwru_adapt_gated.csv and embedded/cwru/uglad_stream_tv_gated.h
"""
import numpy as np
import pandas as pd

import uglad as U
from uglad_stream_int import IntStream

dfc = pd.read_csv("../results/cwru_features.csv")
COLS = [f"f{i}" for i in range(16)]
CFG = dict(D=32, K=32, nu=0.05)


def run_fold(seed, L, contam, gate):
    train_load = 3 if L == 0 else 0
    tr = dfc[(dfc.label == 0) & (dfc.load == train_load)]
    te_n = dfc[(dfc.label == 0) & (dfc.load == L)]
    te_a = dfc[(dfc.label == 1) & (dfc.load == L)]
    half = len(te_n) // 2
    Xa = te_n[COLS].values[:half]
    Xe_n = te_n.iloc[half + 1:]
    Xe_n_vals = Xe_n[COLS].values
    Xe_a = te_a[COLS].values
    rng = np.random.default_rng(seed * 91 + 7)
    if contam > 0:
        k = int(round(contam * len(Xa)))
        repl = rng.choice(len(Xe_a), k, replace=False)
        Xa = Xa.copy()
        Xa[rng.choice(len(Xa), k, replace=False)] = Xe_a[repl]
    m = U.UGLAD(**CFG, seed=seed).fit(tr[COLS].values)
    q = U.UGLADQuant(m)
    xq_ad = q._q(Xa).astype(int)
    xq_en = q._q(Xe_n_vals).astype(int)
    xq_ea = q._q(Xe_a).astype(int)
    thr0 = np.quantile(q.score(te_n[COLS].values[:half]), 0.99)
    Xe_all = np.vstack([Xe_n_vals, Xe_a])
    ye = np.r_[np.zeros(len(xq_en), int), np.ones(len(xq_ea), int)]
    s0 = q.score(Xe_all)
    st = IntStream(q.Cq_, q.kdq_, q.rec_)
    acts, n_reject = [], 0
    if gate == 3:
        # variant C: trimming gate on ABSORPTION only (per 64-window block the
        # top 10% by fused rank never become prototypes), while every window
        # is buffered for recalibration so the thresholds see the true stream
        CH, TRIM = 64, 0.10
        for s0_ in range(0, len(xq_ad), CH):
            blk = list(range(s0_, min(s0_ + CH, len(xq_ad))))
            keys = {}
            for i in blk:
                x = xq_ad[i]
                sG_i = int(q._score_global_int(np.asarray(x)[None])[0])
                uG_i = int(np.searchsorted(np.asarray(q.thG_), sG_i, side="right"))
                uL_i = int(np.searchsorted(np.asarray(q.thL_), int(q._score_local_int(np.asarray(x)[None])[0]), side="right"))
                keys[i] = (max(uG_i, uL_i), sG_i)
            order = sorted(blk, key=lambda i: keys[i])
            n_cut = int(len(blk) * TRIM)
            cut = set(order[len(blk) - n_cut:]) if n_cut else set()
            n_reject += len(cut)
            for i in blk:
                x = xq_ad[i]
                if i not in cut:
                    acts.append(st.observe(x))
                st.bufG.append(int(q._score_global_int(np.asarray(x)[None])[0]))
                st.bufL.append(int(st.local(x)))
    elif gate == 2:
        # variant B: gate ABSORPTION only (top-bucket windows never become
        # prototypes), but buffer every window for recalibration so the
        # thresholds keep seeing the true stream
        for x in xq_ad:
            sG_i = int(q._score_global_int(np.asarray(x)[None])[0])
            uG_i = int(np.searchsorted(np.asarray(q.thG_), sG_i, side="right"))
            uL_i = int(np.searchsorted(np.asarray(q.thL_), int(q._score_local_int(np.asarray(x)[None])[0]), side="right"))
            rejected = max(uG_i, uL_i) >= 63
            n_reject += int(rejected)
            if not rejected:
                acts.append(st.observe(x))
            st.bufG.append(sG_i)
            st.bufL.append(int(st.local(x)))
    elif not gate:
        for x in xq_ad:
            acts.append(st.observe(x))
            st.bufG.append(int(q._score_global_int(np.asarray(x)[None])[0]))
            st.bufL.append(int(st.local(x)))
    else:
        # trimming gate: per 64-window block, the 10% highest-scoring windows
        # (fused rank under the initial tables) are treated as possible faults
        # and not absorbed. Under a pure operating-point shift most windows
        # alarm, so an absolute alarm gate would reject the whole stream; the
        # relative trim removes only the extreme tail of each block.
        CH, TRIM = 64, 0.10
        for s0_ in range(0, len(xq_ad), CH):
            blk = list(range(s0_, min(s0_ + CH, len(xq_ad))))
            keys = {}
            for i in blk:
                x = xq_ad[i]
                sG_i = int(q._score_global_int(np.asarray(x)[None])[0])
                uG_i = int(np.searchsorted(np.asarray(q.thG_), sG_i, side="right"))
                uL_i = int(np.searchsorted(np.asarray(q.thL_), int(q._score_local_int(np.asarray(x)[None])[0]), side="right"))
                keys[i] = (max(uG_i, uL_i), sG_i)
            order = sorted(blk, key=lambda i: keys[i])
            n_cut = int(len(blk) * TRIM)
            cut = set(order[len(blk) - n_cut:]) if n_cut else set()
            n_reject += len(cut)
            for i in blk:
                if i in cut:
                    continue
                x = xq_ad[i]
                acts.append(st.observe(x))
                st.bufG.append(int(q._score_global_int(np.asarray(x)[None])[0]))
                st.bufL.append(int(st.local(x)))
    gate_fallback = False
    if len(st.bufG) >= 16:
        st.recalibrate()
    else:
        # too few windows admitted: keep the initial calibration tables
        st.thG = np.asarray(q.thG_)
        st.thL = np.asarray(q.thL_)
        gate_fallback = True
    fu = np.array([st.score(x, int(q._score_global_int(np.asarray(x)[None])[0]))
                   for x in np.vstack([xq_ad, xq_en, xq_ea])])
    thr = np.quantile(fu[:len(xq_ad)], 0.99) if len(xq_ad) - n_reject > 8 else thr0
    s1 = fu[len(xq_ad):]
    return dict(load=L, seed=seed, contam=contam, gate=int(gate),
                n_adapt=len(xq_ad) - n_reject, n_reject=n_reject,
                fpr=float((s1[ye == 0] >= thr).mean()),
                tpr=float((s1[ye == 1] >= thr).mean()),
                auroc=round(U.auroc(s1, ye), 4),
                fallback=int(gate_fallback))


rows = []
for seed in [0, 1, 2, 3, 4]:
    for L in [0, 3]:
        for gate in [False, 2, 3]:
            for c in [0.0, 0.02, 0.05, 0.10]:
                rows.append(run_fold(seed, L, c, gate))
    print(f"seed {seed} done", flush=True)
df = pd.DataFrame(rows)
df.to_csv("../results/cwru_adapt_gated.csv", index=False)
gg = df[df.gate == 2]
print("GATED clean:")
print(gg[gg.contam == 0].groupby("load")[["fpr", "tpr", "auroc"]].mean().round(3).to_string())
print("GATED contaminated:")
print(gg[gg.contam > 0].groupby(["load", "contam"])[["fpr", "tpr", "auroc"]].mean().round(3).to_string())
print("rejected windows (mean):")
print(gg[gg.contam > 0].groupby(["load", "contam"]).n_reject.mean().round(1).to_string())

# ---------------------------------------------------------------- C test data (seed 0, gate on)
# A: train 3 hp -> 0 hp with 10% faults, B: 64 normal windows of the training load
seed, L, contam_g = 0, 0, 0.10
train_load = 3
tr = dfc[(dfc.label == 0) & (dfc.load == train_load)]
te_n = dfc[(dfc.label == 0) & (dfc.load == L)]
te_a = dfc[(dfc.label == 1) & (dfc.load == L)]
half = len(te_n) // 2
Xa = te_n[COLS].values[:half].copy()
rng = np.random.default_rng(seed * 91 + 7)
k = int(round(contam_g * len(Xa)))
repl = rng.choice(len(te_a), k, replace=False)
Xa[rng.choice(len(Xa), k, replace=False)] = te_a[COLS].values[repl]
m = U.UGLAD(**CFG, seed=seed).fit(tr[COLS].values)
q = U.UGLADQuant(m)
xq_a = q._q(Xa).astype(int)
xq_b = q._q(tr[COLS].values[118:182]).astype(int)


def gated_stream(xs):
    """Run the gated update over xs; returns the final state and the admit flags."""
    st = IntStream(q.Cq_, q.kdq_, q.rec_)
    admit = []
    for x in xs:
        sG = int(q._score_global_int(np.asarray(x)[None])[0])
        sL = int(q._score_local_int(np.asarray(x)[None])[0])
        uG = int(np.searchsorted(np.asarray(q.thG_), sG, side="right"))
        uL = int(np.searchsorted(np.asarray(q.thL_), sL, side="right"))
        ok = max(uG, uL) < 63
        admit.append(int(ok))
        if ok:
            st.observe(x)
        st.bufG.append(sG)
        st.bufL.append(int(st.local(x)))
    st.recalibrate()
    return st, admit


thG0 = np.asarray(q.thG_, dtype=np.int64)
thL0 = np.asarray(q.thL_, dtype=np.int64)

def arr(a):
    return "{" + ",".join(str(int(v)) for v in np.asarray(a).ravel()) + "}"


def write_sequence(f, tag, xs, st, admit, initial=False):
    n = f"{tag.upper()}_NAD"
    f.write(f"#define {n} {len(xs)}\n")
    f.write(f"static const int8_t {tag}_ad[{n}][UGLAD_D] = " +
            "{" + ",".join(arr(r) for r in xs) + "};\n")
    f.write(f"static const uint8_t {tag}_admit[{n}] = " + arr(admit) + ";\n")
    if initial:
        f.write(f"static const int32_t {tag}_thG0[63] = " + arr(thG0) + ";\n")
        f.write(f"static const int64_t {tag}_thL0[63] = " + arr(thL0) + ";\n")
    f.write(f"static const int {tag.upper()}_K_FINAL = {st.K};\n")
    f.write(f"static const int32_t {tag}_thG[63] = " + arr(np.rint(st.thG).astype(np.int64)) + ";\n")
    f.write(f"static const int64_t {tag}_thL[63] = " + arr(st.thL) + ";\n")


st_a, admit_a = gated_stream(xq_a)
st_b, admit_b = gated_stream(xq_b)
with open("../embedded/cwru/uglad_stream_tv_gated.h", "w") as f:
    f.write("/* Auto-generated by python/run_adaptation_gated.py - do not edit. */\n")
    f.write("/* A: train 3 hp -> 0 hp, 10% faults. B: normal windows of the training load. */\n")
    f.write("#ifndef UGLAD_STVG_H\n#define UGLAD_STVG_H\n")
    write_sequence(f, "stvg", xq_a, st_a, admit_a, initial=True)
    write_sequence(f, "stvb", xq_b, st_b, admit_b)
    f.write("#endif\n")
print(f"C test data written: A {sum(admit_a)}/{len(xq_a)} admitted, B {sum(admit_b)}/{len(xq_b)} admitted")
