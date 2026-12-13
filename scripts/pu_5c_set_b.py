"""PU 5C set B: ShiftSim with four new LLM agents (c5-c8), written after set A had been evaluated.

`run` trains ShiftSim with set B (`mixB`) and with all eight simulators of sets A and B (`mixAB`, not in the paper)
on seeds 8-15, and each set-B simulator alone on seeds 8-10. `analyse` prints the means and the protocol's
comparisons with ERM, TSM-mix and set A (Welch and Mann-Whitney p-values). Feeds Table II (5C, set B).

Protocol: protocols/pu_5c_set_b.md (hypotheses B1-B3)

Usage:
    python scripts/pu_5c_set_b.py run
    python scripts/pu_5c_set_b.py analyse

Reads:  SHIFTSIM_DATA/dgfd/, simulators/5C_c1 ... 5C_c8
Writes: results/predictions/5C_{mixB,mixAB,c5,c6,c7,c8}_s<seed>.npz
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g84", ROOT / "scripts" / "pu_tsm_mix.py")
g84 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g84)
g81, HID, COND, TASKS, PROBS, go = g84.g81, g84.HID, g84.COND, g84.TASKS, g84.PROBS, g84.go
SEEDS, SET_B = range(8, 16), ["c5", "c6", "c7", "c8"]
t = "5C"; src, tgt = TASKS[t]


def mix(chk, Xs, chains):
    """ShiftSim copies: source window n is transformed by simulator n mod K of the given agents."""
    sims = {c: chk.shift_module(g81.OUT / f"{t}_{c}" / "shift.py") for c in chains}
    T = []
    for X, k in zip(Xs, src):
        Y = np.empty_like(X); n = np.arange(len(X)) % len(chains)
        for i, c in enumerate(chains):
            Y[n == i] = chk.apply(sims[c], X[n == i], COND[k], COND[tgt], 0)
        T.append(Y)
    return T


def run():
    y, yt = np.arange(9600) // 800, np.arange(2400) // 200
    chk = g81.chk_module(t)
    Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
    Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
    have = [c for c in SET_B if (g81.OUT / f"{t}_{c}" / "shift.py").exists()]
    print("set B chains:", have, flush=True)
    T = mix(chk, Xs, have)
    for s in SEEDS:
        go(chk, "mixB", t, s, Xs, T, Xt, y, yt)
    T = mix(chk, Xs, ["c1", "c2", "c3", "c4"] + have)
    for s in SEEDS:
        go(chk, "mixAB", t, s, Xs, T, Xt, y, yt)
    for c in have:
        T = mix(chk, Xs, [c])
        for s in (8, 9, 10):
            go(chk, c, t, s, Xs, T, Xt, y, yt)


def analyse():
    from scipy import stats
    yt = np.arange(2400) // 200
    a = lambda n, ss=SEEDS: 100 * np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in ss])
    A = {n: a(n) for n in ("erm", "hmix", "mix1234", "mixB", "mixAB")}
    for n, v in A.items():
        print(f"{n:8s} mean {v.mean():5.1f} sd {v.std(ddof=1):4.1f} fresh {v[3:].mean():5.1f} {v.round(1)}")
    for c in ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"):
        if (PROBS / f"{t}_{c}_s8.npz").exists():
            v = a(c, (8, 9, 10)); print(f"single {c}: {v.mean():5.1f} {v.round(1)}")
    for p, q in (("mixB", "erm"), ("mixB", "hmix"), ("mixB", "mix1234"), ("mixAB", "erm"), ("mixAB", "mix1234")):
        print(f"{p} - {q}: {A[p].mean() - A[q].mean():+.1f}, wins {int((A[p] > A[q]).sum())}/8, "
              f"Welch p={stats.ttest_ind(A[p], A[q], equal_var=False).pvalue:.4f}, MWU p={stats.mannwhitneyu(A[p], A[q]).pvalue:.4f}")


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]]()
