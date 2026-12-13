"""PU TSM-mix baseline: speed change by standard time-scale modification instead of LLM-written physics.

Three standard ways to change the speed of a signal while keeping its resonance frequencies: phase vocoder (`hpv`),
WSOLA (`hwsola`) and resampling of the linear-prediction residual (`hlpc`). The arm `hmix` (TSM-mix) transforms
source window n with algorithm n mod 3; `hcombo` is TSM-mix + GenAug. `check` tests the algorithms on synthetic
impact trains and on source windows only. `run` trains hmix and hcombo on seeds 8-15 and each algorithm alone on
seeds 8-10. `analyse` prints the protocol's comparisons. The training wrapper go() is reused by later PU scripts.
Feeds Table II.

Protocol: protocols/pu_tsm_mix.md

Usage:
    python scripts/pu_tsm_mix.py check
    python scripts/pu_tsm_mix.py run
    python scripts/pu_tsm_mix.py analyse

Reads:  SHIFTSIM_DATA/dgfd/; analyse also the stored runs of the other PU arms
Writes: results/predictions/<task>_{hmix,hcombo,hpv,hwsola,hlpc}_s<seed>.npz, results/pu_tsm_mix.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g82", ROOT / "scripts" / "pu_baselines.py")
g82 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g82)
g81, HID, COND, TASKS, PROBS = g82.g81, g82.HID, g82.COND, g82.TASKS, g82.PROBS
N, SEEDS = 3200, range(8, 16)


def extend(X, n, f=128):
    """Tile the windows with f-sample linear crossfades until each row has at least n samples."""
    w = np.linspace(0, 1, f)
    out = X
    while out.shape[1] < n:
        out = np.concatenate([out[:, :-f], out[:, -f:] * (1 - w) + X[:, :f] * w, X[:, f:]], 1)
    return out


def hwsola(X, r, L=256, H=128, S=64):
    """WSOLA: overlap-add of Hann frames (length L, hop H). Output frame k is read near input position k H r,
    shifted by up to S samples to best match the natural continuation of the previous frame."""
    K = (N + L) // H + 2
    X = extend(X, int(K * H * r) + L + 2 * S + H + 8)
    win = np.hanning(L + 1)[:L]; n = len(X); rows = np.arange(n)[:, None]
    out = np.zeros((n, K * H + L)); norm = np.zeros(K * H + L)
    pos = np.zeros(n, int); off = np.arange(-S, S + 1)
    for k in range(K):
        if k:
            nat = X[rows, np.minimum(pos + H, X.shape[1] - L)[:, None] + np.arange(L)]   # natural continuation
            cand = np.clip(int(round(k * H * r)) + off, 0, X.shape[1] - L)
            seg = X[:, cand[:, None] + np.arange(L)]                                     # n, 2S+1, L
            sc = np.einsum("nl,nol->no", nat, seg) / (np.linalg.norm(seg, axis=2) + 1e-9)
            pos = cand[sc.argmax(1)]
        out[:, k * H:k * H + L] += X[rows, pos[:, None] + np.arange(L)] * win
        norm[k * H:k * H + L] += win
    return out[:, H:H + N] / np.maximum(norm[H:H + N], 1e-6)


def hpv(X, r, L=256, H=64):
    """Phase vocoder: STFT magnitudes interpolated at frame position k r, phases advanced by the measured
    instantaneous frequency of each bin."""
    X = extend(X, int((N + 2 * L) * r) + 4 * L)
    win = np.hanning(L + 1)[:L]
    nf = (X.shape[1] - L) // H + 1
    D = np.fft.rfft(X[:, np.arange(nf)[:, None] * H + np.arange(L)] * win)               # n, frames, bins
    adv = 2 * np.pi * H * np.arange(L // 2 + 1) / L
    K = (N + 2 * L) // H
    assert int(K * r) + 1 < nf
    ph = np.angle(D[:, 0])
    out = np.zeros((len(X), K * H + L)); norm = np.zeros(K * H + L)
    for k in range(K):
        t = k * r; i = int(t); a = t - i
        mag = (1 - a) * np.abs(D[:, i]) + a * np.abs(D[:, i + 1])
        out[:, k * H:k * H + L] += np.fft.irfft(mag * np.exp(1j * ph), L) * win
        norm[k * H:k * H + L] += win ** 2
        d = np.angle(D[:, i + 1]) - np.angle(D[:, i]) - adv
        ph = ph + adv + d - 2 * np.pi * np.round(d / (2 * np.pi))
    return out[:, L:L + N] / np.maximum(norm[L:L + N], 1e-6)


def hlpc(X, r, p=32):
    """Linear prediction of order p: whiten each window with its LPC filter, resample the residual by r (cubic) and
    filter it again, so that the spectral envelope (the resonances) stays and the impact timing scales by 1/r."""
    from scipy.linalg import solve_toeplitz
    from scipy.ndimage import map_coordinates
    from scipy.signal import lfilter
    E = extend(X, int((N + 8) * r) + 64)
    t = np.arange(N) * r
    out = np.empty((len(X), N))
    for i in range(len(X)):
        m = X[i].mean(); z = X[i] - m
        ac = np.correlate(z, z, "full")[N - 1:N + p]
        A = np.concatenate([[1.0], -solve_toeplitz(ac[:p], ac[1:p + 1])])
        res = lfilter(A, [1.0], E[i] - m)
        out[i] = lfilter([1.0], A, map_coordinates(res, [t], order=3, mode="nearest"))
    return out


SIMS = {"hpv": hpv, "hwsola": hwsola, "hlpc": hlpc}


def sim(name, X, fc, tc):
    r = tc["rpm"] / fc["rpm"]
    if abs(r - 1) < 1e-9:
        return np.array(X, dtype=np.float32)
    X = np.asarray(X, np.float64)
    # blocks of 400 windows limit the memory of the frame arrays
    Y = np.concatenate([SIMS[name](X[j:j + 400], r) for j in range(0, len(X), 400)]).astype(np.float32)
    assert Y.shape == X.shape and np.isfinite(Y).all(), name
    return Y


def hmix(X, fc, tc):
    """TSM-mix: window n is transformed by algorithm n mod 3."""
    Y = np.empty(X.shape, np.float32); n = np.arange(len(X)) % 3
    for i, name in enumerate(SIMS):
        Y[n == i] = sim(name, X[n == i], fc, tc)
    return Y


def envelope(y):
    """Hilbert envelope (magnitude of the analytic signal)."""
    H = np.zeros(N); H[0] = 1; H[1:N // 2] = 2; H[N // 2] = 1
    return np.abs(np.fft.ifft(np.fft.fft(y) * H))


def check():
    """Test the algorithms without target data: impact period, resonance peak and rms on synthetic impact trains
    (period 836 samples, 4 kHz resonance), then spectral shape and kurtosis of load8 source windows moved to
    900 r/min."""
    fs = 64000.0; t = np.arange(N) / fs; rng = np.random.default_rng(0)
    f = np.fft.rfftfreq(N, 1 / fs)

    def train(period, f0=4000.0):
        x = 0.02 * rng.standard_normal(N)
        for k in np.arange(0.001, N / fs, period / fs):
            s = t >= k
            x[s] += np.exp(-(t[s] - k) * 1500) * np.sin(2 * np.pi * f0 * (t[s] - k))
        return x

    def period(y):
        e = envelope(y); e = e - e.mean()
        return 250 + int(np.correlate(e, e, "full")[N - 1:][250:2000].argmax())

    X = np.stack([train(836) for _ in range(40)])
    print("source period", np.median([period(x) for x in X]))
    for r in (900 / 1500, 1500 / 900):
        for name in SIMS:
            t0 = time.time(); Y = sim(name, X, {"rpm": 1.0}, {"rpm": r}); dt = 1e3 * (time.time() - t0) / 40
            spec = (np.abs(np.fft.rfft(Y)) ** 2).mean(0)
            print(f"r={r:.2f} {name:7s} impact period {np.median([period(y) for y in Y]):6.0f} (want {836 / r:.0f}); "
                  f"resonance peak {f[spec[50:].argmax() + 50]:.0f} Hz (want ~4000); rms ratio {Y.std() / X.std():.2f}; {dt:.1f} ms/win")
    Xr = np.array(np.load(HID / "load8_train.npy", mmap_mode="r")[::60], np.float64)
    for name in SIMS:
        Y = sim(name, Xr, COND[8], dict(COND[8], rpm=900))
        z = lambda Z: Z - Z.mean(1, keepdims=True)
        a, b = (np.log10((np.abs(np.fft.rfft(z(Z))) ** 2).mean(0)[100:1200].reshape(-1, 50).mean(1)) for Z in (Xr, Y))
        k = lambda Z: np.median(((z(Z) / Z.std(1, keepdims=True)) ** 4).mean(1))
        print(f"load8 -> 900 rpm {name:7s} log-band-shape corr (2-24 kHz) {np.corrcoef(a, b)[0, 1]:.3f}, kurtosis {k(Xr):.1f} -> {k(Y):.1f}")


def mem_gb():
    """(free physical memory, free commit charge, private memory of this process) in GB on Windows.

    On other systems it returns infinite free memory, so the memory wait in go() is skipped.
    """
    if sys.platform != "win32":
        return float("inf"), float("inf"), 0.0
    import ctypes
    from ctypes import wintypes

    class M(ctypes.Structure):
        _fields_ = [("n", wintypes.DWORD), ("load", wintypes.DWORD)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "ae")]

    class P(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("pf", wintypes.DWORD)] + [(k, ctypes.c_size_t) for k in
                    ("pws", "ws", "a", "b", "c", "d", "pfu", "ppfu", "priv")]
    m = M(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    p = P(); p.cb = ctypes.sizeof(p)
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = wintypes.HANDLE
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    fn(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return m.ap / 2 ** 30, m.ac / 2 ** 30, p.priv / 2 ** 30


def go(chk, name, t, s, Xs, T, Xt, y, yt):
    """Train one arm and seed with train() of pu_set_a_single_vs_mix.py and store the softmax outputs.

    Skips finished runs, waits for free memory and retries after CUDA out-of-memory errors (the GPU was shared).
    """
    f = PROBS / f"{t}_{name}_s{s}.npz"
    if f.exists():
        return
    import ctypes
    import torch
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below-normal priority keeps the machine responsive
    while mem_gb()[0] < 4 or mem_gb()[1] < 10:                               # guard against exhausting the Windows commit limit
        print(f"waiting for memory: {mem_gb()}", flush=True); time.sleep(120)
    print(f"  memory before run (free RAM, free commit, this process) GB: {tuple(round(v, 1) for v in mem_gb())}", flush=True)
    P = None
    for attempt in range(60):                                  # shared GPU: on out-of-memory, wait and restart
        t0 = time.time()
        try:
            _, P = g81.train(chk, Xs + T, [y] * (len(Xs) + len(T)), {"test": Xt}, s)
        except torch.cuda.OutOfMemoryError:
            print(f"{t} {name} seed {s}: out of memory, retry {attempt + 1}", flush=True)
        if P is not None:
            break
        torch.cuda.empty_cache(); time.sleep(60)
    assert P is not None, "gave up after 60 retries"
    np.savez_compressed(f, test=P["test"].astype(np.float16))
    print(f"{t} {name} seed {s}: test {(P['test'].argmax(1) == yt).mean():.4f}  ({time.time() - t0:.0f} s)", flush=True)


def run():
    y, yt = np.arange(9600) // 800, np.arange(2400) // 200
    for t, (src, tgt) in TASKS.items():
        chk = g81.chk_module(t)
        Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
        Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
        T = [hmix(X, COND[k], COND[tgt]) for X, k in zip(Xs, src)]
        for s in SEEDS:
            go(chk, "hmix", t, s, Xs, T, Xt, y, yt)
        G = [g82.generic(X, 1000 + j) for j, X in enumerate(Xs)]
        for s in SEEDS:
            go(chk, "hcombo", t, s, Xs, T + G, Xt, y, yt)
        del T, G
        for name in SIMS:
            T = [sim(name, X, COND[k], COND[tgt]) for X, k in zip(Xs, src)]
            for s in (8, 9, 10):
                go(chk, name, t, s, Xs, T, Xt, y, yt)
            del T


def analyse():
    import pandas as pd
    from scipy import stats
    yt = np.arange(2400) // 200; rows = []
    for t in TASKS:
        a = lambda n, ss: np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in ss])
        A = {n: a(n, SEEDS) for n in ("erm", "g1naive", "g2generic", "g2x2", "mix1234", "combo", "hmix", "hcombo")}
        for n, v in A.items():
            rows += [dict(task=t, arm=n, seed=s, test_acc=x) for s, x in zip(SEEDS, v)]
            print(f"{t} {n:10s} mean {100 * v.mean():5.1f} sd {100 * v.std(ddof=1):4.1f}  fresh {100 * v[3:].mean():5.1f}  {np.round(100 * v, 1)}")
        for n in ("hpv", "hwsola", "hlpc", "c1", "c2", "c3", "c4"):
            v = a(n, (8, 9, 10))
            rows += [dict(task=t, arm=f"SINGLE_{n}", seed=s, test_acc=x) for s, x in zip((8, 9, 10), v)]
            print(f"{t} single {n:7s} seeds 8-10: {100 * v.mean():5.1f}  {np.round(100 * v, 1)}")
        for p, q in (("mix1234", "hmix"), ("hmix", "erm"), ("hmix", "g1naive"), ("combo", "hcombo"), ("hcombo", "g2x2"), ("hcombo", "g2generic")):
            print(f"   {p} - {q}: {100 * (A[p].mean() - A[q].mean()):+.1f}, wins {int((A[p] > A[q]).sum())}/8, "
                  f"Welch p={stats.ttest_ind(A[p], A[q], equal_var=False).pvalue:.4f}, MWU p={stats.mannwhitneyu(A[p], A[q]).pvalue:.4f}")
    pd.DataFrame(rows).to_csv(ROOT / "results" / "pu_tsm_mix.csv", index=False)


if __name__ == "__main__":
    {"check": check, "run": run, "analyse": analyse}[sys.argv[1]]()
