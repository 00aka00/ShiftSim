"""PU GenAug x2 control, ERM seeds 8-10 on the common training code, and a repeatability test.

Trains `g2x2` (GenAug x2: two independent GenAug copies per source window, the same training-set size as ShiftSim +
GenAug) on seeds 8-15, and ERM on seeds 8-10 with train() of pu_set_a_single_vs_mix.py, so that all ERM seeds come
from one code path. On 5C it also re-trains ERM seed 11 (`REPEATerm`) and the single simulator c1 seed 8
(`REPEATc1`) with identical code and seed, and c1 seed 8 once more with the original check.py train_cnn(). This
tests whether an earlier difference between two c1 runs (27.1 vs 47.1 %) comes from non-deterministic GPU kernels.

Protocol: protocols/pu_baselines.md, addendum 2 (arms G2x2, ERM8, REPEAT; hypothesis K4)

Usage:
    python scripts/pu_genaug_x2.py

Reads:  SHIFTSIM_DATA/dgfd/, simulators/5C_c1/
Writes: results/predictions/<task>_{erm,g2x2}_s<seed>.npz, 5C_REPEATerm_s11.npz, 5C_REPEATc1_s8.npz
"""
import importlib.util, json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g82", ROOT / "scripts" / "pu_baselines.py")
g82 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g82)
g81, HID, COND, TASKS, PROBS = g82.g81, g82.HID, g82.COND, g82.TASKS, g82.PROBS
y, yt = np.arange(9600) // 800, np.arange(2400) // 200


def go(chk, name, t, s, Xs, T, Xt):
    f = PROBS / f"{t}_{name}_s{s}.npz"
    if f.exists():
        return
    t0 = time.time()
    _, P = g81.train(chk, Xs + T, [y] * (len(Xs) + len(T)), {"test": Xt}, s)
    np.savez_compressed(f, test=P["test"].astype(np.float16))
    print(f"{t} {name} seed {s}: test {(P['test'].argmax(1) == yt).mean():.4f}  ({time.time() - t0:.0f} s)", flush=True)


for t, (src, tgt) in TASKS.items():
    chk = g81.chk_module(t)
    Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
    Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
    for s in (8, 9, 10):
        go(chk, "erm", t, s, Xs, [], Xt)
    if t == "5C":
        go(chk, "REPEATerm", t, 11, Xs, [], Xt)
        m = chk.shift_module(g81.OUT / "5C_c1" / "shift.py")
        T = [chk.apply(m, X, COND[k], COND[tgt], 0) for X, k in zip(Xs, src)]
        go(chk, "REPEATc1", t, 8, Xs, T, Xt)
        a = chk.train_cnn(Xs + T, [y] * 6, Xt, yt, seed=8)
        print(f"5C c1 seed 8 with ORIGINAL check.py train_cnn: test {a:.4f}", flush=True)
        del T
    T = [g82.generic(X, b + j) for b in (1000, 2000) for j, X in enumerate(Xs)]
    for s in range(8, 16):
        go(chk, "g2x2", t, s, Xs, T, Xt)
    del T
