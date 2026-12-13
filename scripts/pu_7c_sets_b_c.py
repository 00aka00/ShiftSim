"""PU 7C sets B and C: ShiftSim with eight more LLM agents, plus the sensitivity set.

Set B = c5, c6, c13, c8 (c13 replaces c7, excluded under addendum 1 of the protocol); set C = c9-c12; the
sensitivity set B7 = c5-c8 keeps c7. Simulators listed in results/pu_7c_failed_checks.json (written before
training; the list is empty) are left out. `run` trains ShiftSim (`mixB`, `mixC`, `mixB7`) and ShiftSim +
GenAug (`comboB`, `comboC`, `comboB7`) on seeds 8-15, re-runs of ERM and GenAug x2 on seeds 8-11 (`ermNEW`,
`g2x2NEW`) to measure drift, and each simulator alone on seeds 8-10. `analyse` prints the protocol tests E1-E6.
Feeds Table II.

Protocol: protocols/pu_7c_sets_b_c.md (hypotheses E1-E6)
Agent isolation while the simulators were written: audit/isolation/isolate_pu_7c_sets_b_c.py

Usage:
    python scripts/pu_7c_sets_b_c.py run
    python scripts/pu_7c_sets_b_c.py analyse

Reads:  results/pu_7c_failed_checks.json, SHIFTSIM_DATA/dgfd/, simulators/7C_c1 ... 7C_c13
Writes: results/predictions/7C_<arm>_s<seed>.npz
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g84", ROOT / "scripts" / "pu_tsm_mix.py")
g84 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g84)
g81, g82, HID, COND, TASKS, PROBS, go = g84.g81, g84.g82, g84.HID, g84.COND, g84.TASKS, g84.PROBS, g84.go
SEEDS = range(8, 16)
# sets B and C as fixed in addenda 1 and 2 of the protocol; B7 = sensitivity set with c7
SETS = {"B": ["c5", "c6", "c13", "c8"], "C": ["c9", "c10", "c11", "c12"], "B7": ["c5", "c6", "c7", "c8"]}
t = "7C"; src, tgt = TASKS[t]
FAILED = ROOT / "results" / "pu_7c_failed_checks.json"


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
    import json
    assert FAILED.exists(), "write results/pu_7c_failed_checks.json (a list) before training"
    failed = set(json.loads(FAILED.read_text()))
    y, yt = np.arange(9600) // 800, np.arange(2400) // 200
    chk = g81.chk_module(t)
    Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
    Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
    have = {n: [c for c in cs if c not in failed] for n, cs in SETS.items()}
    print("chains:", have, "src", src, "tgt", tgt, flush=True)
    for n, cs in have.items():
        T = mix(chk, Xs, cs)
        for s in SEEDS:
            go(chk, f"mix{n}", t, s, Xs, T, Xt, y, yt)
        G = [g82.generic(X, 1000 + j) for j, X in enumerate(Xs)]
        for s in SEEDS:
            go(chk, f"combo{n}", t, s, Xs, T + G, Xt, y, yt)
        del T, G
    for s in (8, 9, 10, 11):
        go(chk, "ermNEW", t, s, Xs, [], Xt, y, yt)
    G = [g82.generic(X, b + j) for b in (1000, 2000) for j, X in enumerate(Xs)]
    for s in (8, 9, 10, 11):
        go(chk, "g2x2NEW", t, s, Xs, G, Xt, y, yt)
    del G
    for c in sorted({c for cs in have.values() for c in cs}, key=lambda c: int(c[1:])):
        if True:
            T = mix(chk, Xs, [c])
            for s in (8, 9, 10):
                go(chk, c, t, s, Xs, T, Xt, y, yt)


def analyse():
    from scipy import stats
    yt = np.arange(2400) // 200
    a = lambda n, ss=SEEDS: 100 * np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in ss])
    names = ("erm", "hmix", "g2generic", "g2x2", "hcombo", "mix1234", "mixB", "mixC", "mixB7", "combo", "comboB", "comboC", "comboB7")
    A = {n: a(n) for n in names}
    for n, v in A.items():
        print(f"{n:10s} mean {v.mean():5.1f} sd {v.std(ddof=1):4.1f} {v.round(1)}")
    for n, r in (("ermNEW", "erm"), ("g2x2NEW", "g2x2")):
        print(n, "(seeds 8-11)", a(n, range(8, 12)).round(1), "stored", a(r, range(8, 12)).round(1))
    for lab, q, arms in (("E1", "erm", "mix"), ("E2", "hmix", "mix"), ("E3", "g2generic", "mix"), ("E4", "g2x2", "combo"), ("E5", "hcombo", "combo")):
        for k in ("", "B", "C", "B7"):
            p = (arms if k else ("mix1234" if arms == "mix" else "combo")) + k
            print(f"{lab} {p} - {q}: {A[p].mean() - A[q].mean():+.1f}, wins {int((A[p] > A[q]).sum())}/8, "
                  f"Welch p={stats.ttest_ind(A[p], A[q], equal_var=False).pvalue:.4f}, MWU p={stats.mannwhitneyu(A[p], A[q]).pvalue:.4f}")
    for lab, ns in (("MIX", ("mix1234", "mixB", "mixC")), ("COMBO", ("combo", "comboB", "comboC"))):
        m = np.array([A[p].mean() for p in ns]); h = stats.t.ppf(0.975, 2) * m.std(ddof=1) / 3 ** 0.5
        print(f"E6 {lab} set means {m.round(1)} B,C only {m[1:].mean():.1f}; mean of three {m.mean():.1f}, t-interval [{m.mean() - h:.1f}, {m.mean() + h:.1f}]")
    print("singles", {c: round(float(a(c, (8, 9, 10)).mean()), 1) for c in [f"c{i}" for i in range(1, 14)]})


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]]()
