"""PU baselines without LLM agents (Resample, GenAug) and their comparison with ShiftSim set A.

`run` trains on seeds 8-15 the arms `g1naive` (Resample: each source window resampled in time by the speed ratio),
`g2generic` (GenAug: random time stretch, spectral tilt and additive noise per window) and `combo` (ShiftSim +
GenAug). `analyse` prints, for ERM, Resample, GenAug, GenAug x2, ShiftSim set A and ShiftSim + GenAug, the mean and
sd over seeds and the protocol's comparisons with Wilcoxon, Welch and Mann-Whitney p-values. Feeds Table II.

Protocol: protocols/pu_baselines.md (hypotheses C1-C3, K1-K4)

Usage:
    python scripts/pu_baselines.py run
    python scripts/pu_baselines.py analyse

Reads:  SHIFTSIM_DATA/dgfd/, simulators/{5C,7C}_c{1,2,3,4}/; analyse also the stored erm, g2x2 and mix1234 runs
Writes: results/predictions/<task>_{g1naive,g2generic,combo}_s<seed>.npz, results/pu_baselines.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
s81 = importlib.util.spec_from_file_location("g81", ROOT / "scripts" / "pu_set_a_single_vs_mix.py")
g81 = importlib.util.module_from_spec(s81); s81.loader.exec_module(g81)
HID, COND, TASKS, PROBS = g81.HID, g81.COND, g81.TASKS, g81.PROBS
SEEDS = range(8, 16)
N = 3200


def stretch(x, r, off):
    """y(t) = x(off + r t), linearly interpolated on a mirrored periodic extension of x."""
    t = off + np.arange(N) * r
    xx = np.concatenate([x, x[::-1], x])                      # mirrored extension, no jump at the seams
    return np.interp(t % len(xx), np.arange(len(xx)), xx).astype(np.float32)


def naive(X, fc, tc):
    """Resample: stretch every window by the speed ratio, which also moves the resonance frequencies."""
    r = tc["rpm"] / fc["rpm"]
    if abs(r - 1) < 1e-9:
        return np.array(X, dtype=np.float32)
    return np.stack([stretch(x, r, 0.0) for x in X])


def generic(X, seed):
    """GenAug, per window: time stretch log-uniform in [0.6, 1/0.6] with a random offset, spectral tilt
    (f / 1 kHz)^a with a uniform in [-0.5, 0.5], and white noise at an SNR uniform in 5-30 dB."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(N, 1 / 64000); f[0] = f[1]
    out = np.empty((len(X), N), np.float32)
    for i, x in enumerate(np.asarray(X, dtype=np.float64)):
        r = np.exp(rng.uniform(np.log(0.6), -np.log(0.6)))
        y = stretch(x, r, rng.uniform(0, N))
        y = np.fft.irfft(np.fft.rfft(y) * (f / 1000.0) ** rng.uniform(-0.5, 0.5), N)
        snr = rng.uniform(5, 30)
        y = y + rng.standard_normal(N) * y.std() * 10 ** (-snr / 20)
        out[i] = y
    return out


def mix_copies(t, Xs, src, tgt):
    """ShiftSim copies of set A: source window n is transformed by simulator n mod 4."""
    chk = g81.chk_module(t)
    sims = {c: chk.shift_module(g81.OUT / f"{t}_{c}" / "shift.py") for c in g81.CHAINS}
    T = []
    for X, k in zip(Xs, src):
        Y = np.empty_like(X)
        for i, c in enumerate(g81.CHAINS):
            rows = np.flatnonzero(np.arange(len(X)) % len(g81.CHAINS) == i)
            Y[rows] = chk.apply(sims[c], X[rows], COND[k], COND[tgt], 0)
        T.append(Y)
    return T


def run():
    for t, (src, tgt) in TASKS.items():
        chk = g81.chk_module(t)
        Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
        y = np.arange(9600) // 800; yt = np.arange(2400) // 200
        Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
        aug = {"g1naive": lambda: [naive(X, COND[k], COND[tgt]) for X, k in zip(Xs, src)],
               "g2generic": lambda: [generic(X, 1000 + j) for j, X in enumerate(Xs)],
               "combo": lambda: mix_copies(t, Xs, src, tgt) + [generic(X, 1000 + j) for j, X in enumerate(Xs)]}
        for name, make in aug.items():
            if all((PROBS / f"{t}_{name}_s{s}.npz").exists() for s in SEEDS):
                continue
            T = make()
            for s in SEEDS:
                f = PROBS / f"{t}_{name}_s{s}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                _, P = g81.train(chk, Xs + T, [y] * (len(Xs) + len(T)), {"test": Xt}, s)
                np.savez_compressed(f, test=P["test"].astype(np.float16))
                print(f"{t} {name} seed {s}: test {(P['test'].argmax(1) == yt).mean():.4f}  ({time.time() - t0:.0f} s)", flush=True)
            del T


def analyse():
    """All arms use seeds 8-15 and train() of pu_set_a_single_vs_mix.py. PU training is not repeatable (see
    pu_genaug_x2.py), so pairing by seed may carry no information; the unpaired Welch and Mann-Whitney tests are
    printed next to the paired Wilcoxon test."""
    import pandas as pd
    from scipy import stats
    yt = np.arange(2400) // 200
    names = {"ERM": "erm", "G1 naive rpm resampling": "g1naive", "G2 generic": "g2generic", "G2x2 two generic copies": "g2x2",
             "MIX 4 LLM simulators": "mix1234", "COMBO MIX + G2": "combo"}
    pairs = [("MIX 4 LLM simulators", "ERM"), ("MIX 4 LLM simulators", "G1 naive rpm resampling"), ("MIX 4 LLM simulators", "G2 generic"),
             ("G2 generic", "ERM"), ("COMBO MIX + G2", "ERM"), ("COMBO MIX + G2", "MIX 4 LLM simulators"), ("COMBO MIX + G2", "G2 generic"),
             ("COMBO MIX + G2", "G2x2 two generic copies"), ("G2x2 two generic copies", "G2 generic")]
    rows = []
    for t in TASKS:
        a = lambda n, s: float((np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean())
        arms = {k: np.array([a(n, s) for s in SEEDS]) for k, n in names.items()}
        for k, v in arms.items():
            rows += [dict(task=t, arm=k, seed=s, test_acc=x) for s, x in zip(SEEDS, v)]
            print(f"{t} {k:26s} mean {100 * v.mean():5.1f}  sd {100 * v.std(ddof=1):4.1f}  fresh(11-15) {100 * v[3:].mean():5.1f}  {np.round(100 * v, 1)}")
        for p, q in pairs:
            d = arms[p] - arms[q]
            print(f"   {p} - {q}: {100 * d.mean():+.1f}, wins {int((d > 0).sum())}/8, Wilcoxon p={stats.wilcoxon(arms[p], arms[q]).pvalue:.3f}, "
                  f"Welch p={stats.ttest_ind(arms[p], arms[q], equal_var=False).pvalue:.4f}, MWU p={stats.mannwhitneyu(arms[p], arms[q]).pvalue:.4f}")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "pu_baselines.csv", index=False)


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]]()
