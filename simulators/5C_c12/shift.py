"""Physics simulator of a working-condition change for PU bearing vibration (see NOTES.md)."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft, istft, hilbert

FS = 64000
N = 3200
FE = 13500.0            # above this only speed-independent electrical/sensor noise is left (observed on all classes)
GR, HOP, TOL = 160, 80, 48   # WSOLA grain, synthesis hop, search half-range (samples)
PRE, POST = GR + 20, 180   # protected (un-stretched) zone of grain starts around an impact onset
# contact-stiffness modes: low edge, high edge, centre, exponent of f0 ~ F^a   (from load7 vs load8)
MODES = ((2300.0, 4700.0, 3300.0, 0.09), (4700.0, 7200.0, 5800.0, 0.035))
# vibration amplitude vs radial force: node frequencies and exponents of (F2/F1)  (from load7 vs load8)
FN = (0, 800, 1300, 2000, 2800, 3500, 5000, 6000, 8000, 10000, 14000)
FA = (0.0, 0.2, 0.4, 0.25, 0.1, 0.1, 0.15, 0.2, 0.35, 0.0, 0.0)


def _rng(x, seed):
    h = np.frombuffer(np.ascontiguousarray(x, dtype=np.float32).tobytes(), dtype=np.uint32)
    return np.random.default_rng([int(h.sum(dtype=np.uint64) % (2 ** 32)), int(seed) % (2 ** 32)])


def _fftmask(x, m):
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * m, n=x.shape[-1], axis=-1)


def _smooth_step(f, lo, hi):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip((f - lo) / (hi - lo), 0, 1))


def _split(z):
    """z -> vibration estimate v (< FE), hf noise (> FE) and local std of the white electrical noise."""
    f = np.fft.rfftfreq(N, 1 / FS)
    hp = _smooth_step(f, FE - 500, FE + 500)
    hf = _fftmask(z, hp)
    pw = gaussian_filter1d(hf ** 2, 4.0, axis=-1, mode="nearest")
    sig2 = pw * (FS / 2) / (FS / 2 - FE)
    lo = z - hf
    nper, hop = 128, 32
    win = np.hanning(nper + 1)[:-1]
    _, _, Z = stft(lo, FS, window=win, nperseg=nper, noverlap=nper - hop, axis=-1)
    P = np.abs(Z) ** 2 * win.sum() ** 2
    P = gaussian_filter1d(P, 0.7, axis=1, mode="nearest")
    s2 = gaussian_filter1d(sig2, nper / 5, axis=-1, mode="nearest")[:, ::hop]
    s2 = np.concatenate([s2, s2[:, -1:]], 1)[:, :Z.shape[-1]]
    Pe = s2[:, None, :] * (win ** 2).sum()
    g = np.sqrt(np.maximum(1 - Pe / np.maximum(P, 1e-20), 0.01))
    _, v = istft(Z * g, FS, window=win, nperseg=nper, noverlap=nper - hop)
    v = v[:, :N]
    if v.shape[1] < N:
        v = np.pad(v, ((0, 0), (0, N - v.shape[1])))
    return v, hf, np.sqrt(sig2)


def _onsets(v, r):
    """impact onsets of every row: list of sample indices with a minimum spacing"""
    a = gaussian_filter1d(v ** 2, 14.0, axis=-1, mode="nearest") + 1e-12
    up = np.roll(a, -30, 1)
    dn = np.roll(a, 50, 1)
    d = np.clip(0.5 * np.log(up / dn), 0, 2.5)
    sc = d * np.sqrt(up / a.mean(1, keepdims=True))
    sc[:, :60] = 0
    sc[:, -60:] = 0
    gap = max(320.0, (PRE + POST + 60) * max(r, 1.0))
    out = []
    for s in sc:
        s = s.copy()
        ev = []
        while len(ev) < 12:
            i = int(s.argmax())
            if s[i] < 0.9:
                break
            ev.append(i)
            s[max(0, int(i - gap)):int(i + gap)] = 0
        out.append(sorted(ev))
    return out


def _warp(ev, r, t0):
    """output time -> input time: events spaced by 1/r, impact zone copied with slope 1, gaps stretched"""
    ts, ta = [], []
    for o in ev:
        s = (o - t0) / r
        ts += [s - PRE, s + POST]
        ta += [o - PRE, o + POST]
    t = np.arange(0, N + GR + HOP, HOP, dtype=float) - HOP
    if not ts:
        return t0 + t * r
    ts, ta = np.array(ts), np.array(ta)
    y = np.interp(t, ts, ta)
    y = np.where(t < ts[0], ta[0] + (t - ts[0]) * r, y)
    return np.where(t > ts[-1], ta[-1] + (t - ts[-1]) * r, y)


def _stretch(v, r, t0, evs):
    """transient-preserving time-scale change (WSOLA): resonances and decay keep their own time scale"""
    n = len(v)
    pos = np.stack([_warp(e, r, t) for e, t in zip(evs, t0)])          # analysis start of each grain
    K = pos.shape[1]
    out = np.zeros((n, K * HOP + GR))
    w = np.hanning(GR + 1)[:-1]
    rows = np.arange(n)[:, None]
    prev = np.round(pos[:, 0]).astype(int)
    lags = np.arange(-TOL, TOL + 1)
    for k in range(K):
        if k:
            c = np.round(pos[:, k]).astype(int)
            ref = v[rows, (prev[:, None] + HOP + np.arange(HOP)) % N]
            seg = v[rows, (c[:, None] - TOL + np.arange(HOP + 2 * TOL)) % N]
            sw = np.lib.stride_tricks.sliding_window_view(seg, HOP, axis=1)
            num = np.einsum("nlj,nj->nl", sw, ref)
            en = np.sqrt(np.einsum("nlj,nlj->nl", sw, sw)) + 1e-9
            best = (num / en - 1e-6 * np.abs(lags)).argmax(1)
            lock = np.abs(pos[:, k] - pos[:, k - 1] - HOP) < 1.0    # inside a protected zone: plain copy
            prev = np.where(lock & (np.abs(prev + HOP - c) <= TOL), prev + HOP, c + lags[best])
        out[:, k * HOP:k * HOP + GR] += w * v[rows, (prev[:, None] + np.arange(GR)) % N]
    return out[:, HOP:HOP + N]


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    rng = [_rng(x, seed) for x in X]
    dc = X.mean(1, keepdims=True).astype(float)
    z = X - dc
    v, hf, sig = _split(z)
    r = float(to_cond["rpm"]) / float(from_cond["rpm"])
    q = float(to_cond["force_n"]) / float(from_cond["force_n"])
    tq = float(to_cond["torque_nm"]) / float(from_cond["torque_nm"])
    changed = min(1.0, abs(math.log(r)) / 0.5 + abs(math.log(q)) / 0.9 + abs(math.log(tq)) / 8)
    f = np.fft.rfftfreq(N, 1 / FS)
    t = np.arange(N) / FS
    u = v.copy()
    # 1. contact stiffness changes with radial force: single-sideband shift of the load-dependent modes
    for lo, hi, f0, a in MODES:
        if q == 1.0:
            break
        m = _smooth_step(f, lo - 150, lo + 150) * (1 - _smooth_step(f, hi - 150, hi + 150))
        b = _fftmask(v, m)
        df = np.array([f0 * (q ** (a * g.uniform(0.7, 1.3)) - 1) for g in rng])[:, None]
        u += np.real(hilbert(b, axis=1) * np.exp(2j * np.pi * df * t)) - b
    # 2. amplitude: force exponents, impact velocity ~ speed^p, contact-pulse corner ~ speed, mode jitter
    lf = np.log(np.maximum(f, 50.0))
    knots = np.log(np.array([300., 800, 1400, 2300, 3300, 4500, 5900, 7800, 10000]))
    G = np.empty((n, len(f)))
    for i, g in enumerate(rng):
        p, fc = g.uniform(0.6, 1.5), math.exp(g.uniform(math.log(1500), math.log(8000)))
        ga = r ** p * np.sqrt((1 + (f / fc) ** 2) / (1 + (f / (fc * r)) ** 2))
        ga = ga * q ** np.interp(f, FN, FA)
        G[i] = ga * np.exp(0.2 * changed * np.interp(lf, knots, g.normal(size=len(knots))))
    u = _fftmask(u, G)
    if abs(r - 1) < 1e-3:
        e = z - v
    else:
        # 3. impact repetition / modulation rates follow the shaft, the ring-down does not
        rr = r * (1 + 0.005 * np.array([g.normal() for g in rng]))
        t0 = np.array([g.uniform(0, max(0.0, N - N * a)) for g, a in zip(rng, rr)])
        evs = _onsets(v, r)
        u = np.concatenate([_stretch(u[i:i + 200], r, t0[i:i + 200], evs[i:i + 200]) for i in range(0, n, 200)])
        # 4. electrical/sensor noise does not depend on speed: keep it at its own level and timing
        wn = np.stack([g.normal(size=N) for g in rng]) * sig
        e = hf + _fftmask(wn, 1 - _smooth_step(f, FE - 500, FE + 500))
    ge = np.array([math.exp(g.normal(0, 0.08 * changed)) for g in rng])[:, None]
    return (dc + u + ge * e).astype(np.float32)
