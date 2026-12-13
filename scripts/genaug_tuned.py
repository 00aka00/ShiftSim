"""GenAug-tuned: GenAug with its stretch range chosen by the same source-only LOSO self-check the agents used.

`select` runs, per task, the leave-one-source-condition-out check (train on two source conditions, test on the
third; 1500 iterations, seed 1) for no augmentation and stretch ranges s = 1.05, 1.15, 1.35 and 1.667 (1.667
is untuned GenAug), and picks the best mean score; ties within 0.1 points go to no augmentation, then to the
smaller s.
`run` trains the chosen setting (`g2t`) on seeds 8-15 with deterministic kernels; on PU it also re-runs ERM with
deterministic kernels (`ermdet`). `analyse` prints the primary tests ShiftSim > GenAug-tuned on 17C and 20C (Holm
over two, Table III) and the secondary comparisons. Feeds Fig. 4 and Tables II and III.

Protocol: protocols/genaug_tuned.md (hypotheses Q1-Q2)

Usage:
    python scripts/genaug_tuned.py select [task ...]   # 15 LOSO runs per task
    python scripts/genaug_tuned.py run [task ...]      # GenAug-tuned and the PU ERM re-run, seeds 8-15
    python scripts/genaug_tuned.py analyse

Reads:  SHIFTSIM_DATA/, simulators/ (check.py); analyse also the stored erm, g2 and mix* runs
Writes: results/genaug_tuned_selection_{task}.json, results/predictions/<task>_{g2t,ermdet}_s<seed>.npz
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


g92 = _load("g92", "scripts/hust_confirmation.py")
OUT, PROBS = g92.OUT, g92.PROBS
# not written; each task has its own selection file, see sel_file()
SEL = ROOT / "results" / "genaug_tuned_selection.json"


def sel_file(t):
    return ROOT / "results" / f"genaug_tuned_selection_{t}.json"


def read_sel():
    return {t: json.loads(sel_file(t).read_text()) for t in ("5C", "7C", "17C", "20C") if sel_file(t).exists()}
N = 3200
CANDS = ["none", 1.05, 1.15, 1.35, 1.667]
SEEDS = range(8, 16)


def rig(t):
    """Data paths, source and target conditions, class count, sampling rate and check module of a task."""
    if t in ("17C", "20C"):
        src, tgt = g92.TASKS[t]
        return dict(src=src, tgt=tgt, fs=25600.0, ncls=9, per=800, chk=g92.chk_module(t),
                    tr=lambda k: g92.HID / f"f{k}_train.npy", te=lambda k: g92.HID / f"f{k}_test.npy")
    g81 = _load("g81", "scripts/pu_set_a_single_vs_mix.py")
    src, tgt = g81.TASKS[t]
    return dict(src=src, tgt=tgt, fs=64000.0, ncls=12, per=800, chk=g81.chk_module(t),
                tr=lambda k: g81.HID / f"load{k}_train.npy", te=lambda k: g81.HID / f"load{k}_test.npy")


def generic_s(X, seed, s, fs):
    """GenAug (pu_baselines.generic, hust_confirmation.generic) with the stretch factor log-uniform in [1/s, s].

    s = 1.667 reproduces GenAug exactly.
    """
    g82 = _load("g82", "scripts/pu_baselines.py")
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(N, 1 / fs); f[0] = f[1]
    lo = np.log(0.6) if s == 1.667 else -np.log(s)
    out = np.empty((len(X), N), np.float32)
    for i, x in enumerate(np.asarray(X, dtype=np.float64)):
        r = np.exp(rng.uniform(lo, -lo))
        y = g82.stretch(x, r, rng.uniform(0, N))
        y = np.fft.irfft(np.fft.rfft(y) * (f / 1000.0) ** rng.uniform(-0.5, 0.5), N)
        snr = rng.uniform(5, 30)
        y = y + rng.standard_normal(N) * y.std() * 10 ** (-snr / 20)
        out[i] = y
    return out


def train(chk, Xs, ys, Xt, seed, ncls, iters):
    """hust_confirmation.train() with the class count as a parameter."""
    g92.NCLS = ncls
    return g92.train(chk, Xs, ys, Xt, seed, iters=iters)


def load(p):
    return np.array(np.load(p, mmap_mode="r"))


def select(tasks):
    g92.det()
    for t in tasks:
        R = rig(t); res = {t: json.loads(sel_file(t).read_text()) if sel_file(t).exists() else {}}
        y = np.arange(R["ncls"] * R["per"]) // R["per"]
        for h in R["src"]:
            others = [k for k in R["src"] if k != h]
            Xs = [load(R["tr"](k)) for k in others]
            Xh = load(R["te"](h)); yh = np.arange(len(Xh)) // (len(Xh) // R["ncls"])
            for c in CANDS:
                key = f"{c}|{h}"
                if key in res[t]:
                    continue
                T = [] if c == "none" else [generic_s(X, 1000 + j, c, R["fs"]) for j, X in enumerate(Xs)]
                t0 = time.time()
                P = train(R["chk"], Xs + T, [y] * (len(Xs) + len(T)), Xh, 1, R["ncls"], 1500)
                res[t][key] = float((P.argmax(1) == yh).mean())
                sel_file(t).write_text(json.dumps(res[t], indent=1))
                print(f"{t} hold {h} cand {c}: {res[t][key]:.4f} ({time.time() - t0:.0f} s)", flush=True)
        sc = {str(c): float(np.mean([res[t][f"{c}|{h}"] for h in R["src"]])) for c in CANDS}
        best = max(sc.values())
        # ties (within 0.1 points) go to no augmentation first, then to the smaller stretch
        choice = next(str(c) for c in CANDS if sc[str(c)] >= best - 0.001)
        res[t]["_scores"], res[t]["_choice"] = sc, choice
        sel_file(t).write_text(json.dumps(res[t], indent=1))
        print(f"{t} LOSO scores {sc} -> choice {choice}", flush=True)


def go(R, t, name, s, Xs, T, Xt):
    f = PROBS / f"{t}_{name}_s{s}.npz"
    if f.exists():
        return
    y = np.arange(R["ncls"] * R["per"]) // R["per"]
    t0 = time.time()
    P = train(R["chk"], Xs + T, [y] * (len(Xs) + len(T)), Xt, s, R["ncls"], 5000)
    np.savez_compressed(f, test=P.astype(np.float16))
    print(f"{t} {name} seed {s}: done ({time.time() - t0:.0f} s)", flush=True)


def run(tasks):
    g92.det()
    sel = read_sel()
    for t in tasks:
        R = rig(t); c = sel[t]["_choice"]
        Xs = [load(R["tr"](k)) for k in R["src"]]; Xt = load(R["te"](R["tgt"]))
        if t in ("5C", "7C"):
            for s in SEEDS:
                go(R, t, "ermdet", s, Xs, [], Xt)
        if c == "none":
            print(f"{t}: NONE chosen, G2T = ERM", flush=True); continue
        if c == "1.667" and t in ("17C", "20C"):
            print(f"{t}: s=1.667 chosen, G2T = stored G2", flush=True); continue
        T = [generic_s(X, 1000 + j, float(c), R["fs"]) for j, X in enumerate(Xs)]
        for s in SEEDS:
            go(R, t, "g2t", s, Xs, T, Xt)


def analyse():
    from scipy import stats
    sel = read_sel()

    def a(t, n):
        k = 12 if t in ("5C", "7C") else 9; N_ = 2400 if k == 12 else 1800
        yt = np.arange(N_) // (N_ // k)
        return 100 * np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in SEEDS])

    prim = []
    for t in ("5C", "7C", "17C", "20C"):
        if t not in sel or "_choice" not in sel[t]:
            continue
        c = sel[t]["_choice"]
        g2t = "erm" if c == "none" else ("g2" if (c == "1.667" and t in ("17C", "20C")) else "g2t")
        print(f"== {t}: LOSO scores {sel[t]['_scores']} -> {c}  (G2T = {g2t})")
        E, G = a(t, "erm"), a(t, g2t)
        print(f"ERM {E.mean():.1f} ({E.std(ddof=1):.1f})  G2T {G.mean():.1f} ({G.std(ddof=1):.1f})")
        if t in ("17C", "20C"):
            M = a(t, "mix")
            d = M - G; p = stats.ttest_rel(M, G, alternative="greater").pvalue if d.std() > 0 else 0.0
            print(f"MIX - G2T {d.mean():+.1f}, wins {(d > 0).sum()}/8, paired p {p:.4f}")
            prim.append((t, p))
            d2 = G - E
            print(f"G2T - ERM {d2.mean():+.1f}, wins {(d2 > 0).sum()}/8, paired p(two-sided) "
                  f"{stats.ttest_rel(G, E).pvalue if d2.std() > 0 else 1.0:.4f}")
        else:
            Ed = a(t, "ermdet")
            print(f"ERM re-run (deterministic) {Ed.mean():.1f} ({Ed.std(ddof=1):.1f})")
            if g2t == "g2t":
                print(f"G2T - ERM re-run {G.mean() - Ed.mean():+.1f}, Welch p(two-sided) {stats.ttest_ind(G, Ed, equal_var=False).pvalue:.4f}")
            for m in (["mix1234", "mixB", "mixC", "mixD"] if t == "5C" else ["mix1234", "mixB", "mixC"]):
                M = a(t, m)
                print(f"{m} - G2T {M.mean() - G.mean():+.1f}, Welch p(one-sided) "
                      f"{stats.ttest_ind(M, G, equal_var=False, alternative='greater').pvalue:.4f}")
    prim.sort(key=lambda x: x[1])
    for i, (t, p) in enumerate(prim):
        print(f"Holm {t} MIX > G2T: p={p:.4f} threshold {0.05 / (len(prim) - i):.4f} -> {'met' if p <= 0.05 / (len(prim) - i) else 'not met'}")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "analyse":
        analyse()
    else:
        {"select": select, "run": run}[cmd](rest or ["5C", "7C", "17C", "20C"])
