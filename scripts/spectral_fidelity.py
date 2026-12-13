"""Spectral distance between simulated and real target-condition windows (exploratory; Section V-E, Fig. 6).

Post hoc: written on 7 Dec 2026, after all accuracy results were known. The real reference is the target-condition
training windows, which no method, agent or earlier analysis used. For each class, the mean log power
spectrum (Welch, 256-sample segments, dB) of the transformed source windows is compared with that of the real
target windows; D is the RMS difference in dB over frequency, averaged over classes. D is computed for the
untransformed sources ("none"), Resample (G1), TSM-mix (HMIX, its three algorithms mixed as in the arm), GenAug
(G2), every single simulator of the main sets, and ShiftSim of each set (window n transformed by simulator
n mod 4). Every 16th window is used, 50 per class and source condition. Also printed: the Spearman correlation
between D of the single simulators and their target accuracy (seeds 8-10), per task and over within-task ranks
pooled across tasks.
make_figures.py plots the results (Fig. 6) and uses rig() and sub() for the envelope spectra of Fig. 7.

Usage:
    python scripts/spectral_fidelity.py

Reads:  SHIFTSIM_DATA/ (source and target training windows), simulators/, results/predictions/
Writes: results/spectral_fidelity.json, results/summaries/spectral_fidelity.txt
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import signal, stats

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


g92 = _load("g92", "scripts/hust_confirmation.py")
g81 = _load("g81", "scripts/pu_set_a_single_vs_mix.py")
g82 = _load("g82", "scripts/pu_baselines.py")
g84 = _load("g84", "scripts/pu_tsm_mix.py")
OUT, PROBS = g92.OUT, g92.PROBS
SINGLES = {"5C": [f"c{i}" for i in range(1, 17)], "7C": [f"c{i}" for i in range(1, 14) if i != 7],
           "17C": ["h2", "h3", "h4", "h9"], "20C": ["h5", "h6", "h7", "h8"]}
SETS = {"5C": {"A": ["c1", "c2", "c3", "c4"], "B": ["c5", "c6", "c7", "c8"], "C": ["c9", "c10", "c11", "c12"], "D": ["c13", "c14", "c15", "c16"]},
        "7C": {"A": ["c1", "c2", "c3", "c4"], "B": ["c5", "c6", "c13", "c8"], "C": ["c9", "c10", "c11", "c12"]},
        "17C": {"H": ["h2", "h3", "h4", "h9"]}, "20C": {"H": ["h5", "h6", "h7", "h8"]}}
MIXNAME = {("5C", "A"): "mix1234", ("5C", "B"): "mixB", ("5C", "C"): "mixC", ("5C", "D"): "mixD",
           ("7C", "A"): "mix1234", ("7C", "B"): "mixB", ("7C", "C"): "mixC", ("17C", "H"): "mix", ("20C", "H"): "mix"}


def rig(t):
    if t in ("17C", "20C"):
        src, tgt = g92.TASKS[t]
        return dict(src=src, tgt=tgt, fs=25600.0, ncls=9, cond=g92.COND, chk=g92.chk_module(t),
                    tr=lambda k: g92.HID / f"f{k}_train.npy", gen=g92.generic)
    src, tgt = g81.TASKS[t]
    return dict(src=src, tgt=tgt, fs=64000.0, ncls=12, cond=g81.COND, chk=g81.chk_module(t),
                tr=lambda k: g81.HID / f"load{k}_train.npy", gen=g82.generic)


def sub(k, R):
    return np.array(np.load(R["tr"](k), mmap_mode="r")[::16], dtype=np.float32)        # 50 windows per class


def lpsd(X, fs):
    """Welch log power spectrum (dB) of every window, 256-sample segments."""
    f, P = signal.welch(X, fs=fs, nperseg=256, axis=1)
    return 10 * np.log10(P + 1e-20)


def dist(Ys, Yt, ncls):
    """Ys, Yt: log-PSD arrays with rows ordered by class (equal count per class)."""
    a, b = Ys.reshape(ncls, -1, Ys.shape[1]).mean(1), Yt.reshape(ncls, -1, Yt.shape[1]).mean(1)
    return float(np.sqrt(((a - b) ** 2).mean(1)).mean())


def acc3(t, n):
    """Mean target accuracy (%) of an arm over seeds 8-10, or None if a run is missing."""
    k = 12 if t in ("5C", "7C") else 9; N_ = 2400 if k == 12 else 1800
    yt = np.arange(N_) // (N_ // k)
    fs_ = [PROBS / f"{t}_{n}_s{s}.npz" for s in (8, 9, 10)]
    if not all(f.exists() for f in fs_):
        return None
    return float(100 * np.mean([(np.load(f)["test"].astype(np.float32).argmax(1) == yt).mean() for f in fs_]))


def main():
    res, log = {}, []
    for t in ("5C", "7C", "17C", "20C"):
        R = rig(t); C = R["cond"]; tgt = R["tgt"]
        Xs = {k: sub(k, R) for k in R["src"]}
        Lt = lpsd(sub(tgt, R), R["fs"])
        def D(fun):            # fun(X, k) -> transformed windows; distance pooled over the source conditions (class-ordered)
            parts = [lpsd(fun(Xs[k], k), R["fs"]) for k in R["src"]]
            ncls = R["ncls"]
            P = np.concatenate([p.reshape(ncls, -1, p.shape[1]) for p in parts], 1).reshape(-1, parts[0].shape[1])
            return dist(P, Lt, ncls)
        r = {"none": D(lambda X, k: X), "G1": D(lambda X, k: g82.naive(X, C[k], C[tgt])),
             "G2": D(lambda X, k: R["gen"](X, 1000 + R["src"].index(k))),
             "HMIX": D(lambda X, k: g84.hmix(X, C[k], C[tgt]))}
        sims = {c: R["chk"].shift_module(OUT / f"{t}_{c}" / "shift.py") for c in SINGLES[t] + (["c7"] if t == "5C" else [])}
        single = {c: D(lambda X, k, c=c: R["chk"].apply(sims[c], X, C[k], C[tgt], 0)) for c in SINGLES[t]}
        mixes = {}
        for st, cs in SETS[t].items():
            def mixf(X, k, cs=cs):
                Y = np.empty_like(X); n = np.arange(len(X)) % 4
                for i, c in enumerate(cs):
                    Y[n == i] = R["chk"].apply(sims[c], X[n == i], C[k], C[tgt], 0)
                return Y
            mixes[st] = D(mixf)
        accs = {c: acc3(t, c) for c in single}
        res[t] = dict(base=r, single=single, mix=mixes, acc=accs)
        line = (f"{t}: none {r['none']:.2f} | G1 {r['G1']:.2f} | HMIX {r['HMIX']:.2f} | G2 {r['G2']:.2f} | singles "
                f"{min(single.values()):.2f}-{max(single.values()):.2f} (mean {np.mean(list(single.values())):.2f}) | MIX "
                + " ".join(f"{k} {v:.2f}" for k, v in mixes.items()))
        print(line, flush=True); log.append(line)
        if len(single) >= 4:
            x = [single[c] for c in single if accs[c] is not None]; y = [accs[c] for c in single if accs[c] is not None]
            rho = stats.spearmanr(x, y)
            line = f"{t}: Spearman(D, single accuracy) rho {rho.statistic:+.2f} p {rho.pvalue:.3f} (n={len(x)})"
            print(line, flush=True); log.append(line)
    # pooled within-task ranks over all 36 singles
    xr, yr = [], []
    for t, v in res.items():
        cs = [c for c in v["single"] if v["acc"][c] is not None]
        xr += list(stats.rankdata([v["single"][c] for c in cs]) / len(cs)); yr += list(stats.rankdata([v["acc"][c] for c in cs]) / len(cs))
    rho = stats.spearmanr(xr, yr)
    line = f"pooled within-task ranks: rho {rho.statistic:+.2f} p {rho.pvalue:.4f} (n={len(xr)})"
    print(line, flush=True); log.append(line)
    (ROOT / "results" / "spectral_fidelity.json").write_text(json.dumps(res, indent=1)); (ROOT / "results" / "summaries" / "spectral_fidelity.txt").write_text("\n".join(log) + "\n")


def env(X, fs, fmax=1000):
    """Mean envelope spectrum (1 kHz high-pass, Hilbert envelope, Hann window) up to fmax; not used by main()."""
    b, a = signal.butter(4, 1000, "highpass", fs=fs)
    e = np.abs(signal.hilbert(signal.filtfilt(b, a, X, axis=1), axis=1)); e -= e.mean(1, keepdims=True)
    S = np.abs(np.fft.rfft(e * np.hanning(X.shape[1]), axis=1)).mean(0); f = np.fft.rfftfreq(X.shape[1], 1 / fs)
    return f[f <= fmax], S[f <= fmax]


if __name__ == "__main__":
    main()
