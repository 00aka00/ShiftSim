"""PU 5C sets C and D: ShiftSim with eight more LLM agents (set C = c9-c12, set D = c13-c16).

Before any training, the simulators were labelled from their code in results/pu_5c_sets_c_d_labels.json (failed
self-checks, and whether each separates electrical interference from the bearing vibration); `run` refuses to start
without that file. `run` trains `mixC` and `mixD` on seeds 8-15, an ERM re-run (`ermNEW`, seeds 8-11) to measure
drift, and each simulator alone on seeds 8-10. `analyse` prints the protocol tests: each set against ERM and
TSM-mix (D1, D2), the mean over the four 5C sets with its t-interval (D3) and the exploratory label test (D4).
Feeds Table II.

Protocol: protocols/pu_5c_sets_c_d.md (hypotheses D1-D4)
Agent isolation while the simulators were written: audit/isolation/isolate_pu_5c_sets_c_d.py

Usage:
    python scripts/pu_5c_sets_c_d.py run
    python scripts/pu_5c_sets_c_d.py analyse

Reads:  results/pu_5c_sets_c_d_labels.json, SHIFTSIM_DATA/dgfd/, simulators/5C_c9 ... 5C_c16
Writes: results/predictions/5C_{mixC,mixD,ermNEW,c9,...,c16}_s<seed>.npz
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g85", ROOT / "scripts" / "pu_5c_set_b.py")
g85 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g85)
g81, HID, PROBS, go, mix, t, src, tgt = g85.g81, g85.HID, g85.PROBS, g85.go, g85.mix, g85.t, g85.src, g85.tgt
SEEDS = range(8, 16)
SETS = {"C": ["c9", "c10", "c11", "c12"], "D": ["c13", "c14", "c15", "c16"]}
LAB = ROOT / "results" / "pu_5c_sets_c_d_labels.json"


def run():
    assert LAB.exists(), "label the simulators (D4) before training"
    y, yt = np.arange(9600) // 800, np.arange(2400) // 200
    chk = g81.chk_module(t)
    Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
    Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
    failed = set(json.loads(LAB.read_text(encoding="utf-8")).get("failed_check", []))
    have = {n: [c for c in cs if c not in failed] for n, cs in SETS.items()}
    print("chains:", have, flush=True)
    for n, cs in have.items():
        T = mix(chk, Xs, cs)
        for s in SEEDS:
            go(chk, f"mix{n}", t, s, Xs, T, Xt, y, yt)
    for s in (8, 9, 10, 11):
        go(chk, "ermNEW", t, s, Xs, [], Xt, y, yt)
    for cs in have.values():
        for c in cs:
            T = mix(chk, Xs, [c])
            for s in (8, 9, 10):
                go(chk, c, t, s, Xs, T, Xt, y, yt)


def analyse():
    from scipy import stats
    yt = np.arange(2400) // 200
    a = lambda n, ss=SEEDS: 100 * np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in ss])
    A = {n: a(n) for n in ("erm", "hmix", "mix1234", "mixB", "mixC", "mixD")}
    for n, v in A.items():
        print(f"{n:8s} mean {v.mean():5.1f} sd {v.std(ddof=1):4.1f} {v.round(1)}")
    print("ermNEW (seeds 8-11)", a("ermNEW", range(8, 12)).round(1), "stored", a("erm", range(8, 12)).round(1))
    for q in ("erm", "hmix"):
        for p in ("mix1234", "mixB", "mixC", "mixD"):
            print(f"{p} - {q}: {A[p].mean() - A[q].mean():+.1f}, wins {int((A[p] > A[q]).sum())}/8, "
                  f"Welch p={stats.ttest_ind(A[p], A[q], equal_var=False).pvalue:.4f}, MWU p={stats.mannwhitneyu(A[p], A[q]).pvalue:.4f}")
    m = np.array([A[p].mean() for p in ("mix1234", "mixB", "mixC", "mixD")])
    h = stats.t.ppf(0.975, 3) * m.std(ddof=1) / 2
    print(f"D3 set means {m.round(1)}, mean of C,D {m[2:].mean():.1f}, mean of four {m.mean():.1f}, 95% t-interval [{m.mean() - h:.1f}, {m.mean() + h:.1f}]")
    S = {c: a(c, (8, 9, 10)).mean() for c in [f"c{i}" for i in range(1, 17)] if (PROBS / f"{t}_{c}_s8.npz").exists()}
    print("singles", {c: round(v, 1) for c, v in S.items()})
    L = json.loads(LAB.read_text(encoding="utf-8"))["separates_interference"]
    g1, g0 = [S[c] for c in L if L[c] and c in S], [S[c] for c in L if not L[c] and c in S]
    print("D4 separates:", np.round(g1, 1), "does not:", np.round(g0, 1))
    if g1 and g0:
        print("   MWU p=%.4f" % stats.mannwhitneyu(g1, g0).pvalue)


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]]()
