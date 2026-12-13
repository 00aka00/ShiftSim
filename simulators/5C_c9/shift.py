"""Physics simulator of a speed / load change for bearing vibration windows (see NOTES.md)."""
import math
import zlib
import numpy as np
from scipy.signal import find_peaks

FS = 64000.0
EMI_CUT = 12500.0        # above: no structural response, only electrical interference / sensor noise
LF_CUT = 900.0           # below: quasi-static defect pulses (shape fixed in roller travel, not in time)
WARP_LO, WARP_HI = 2450.0, 6900.0   # contact-stiffness dependent modes
WARP_EXP = 0.045         # their frequency ~ force ** 0.045
# force exponents of the amplitude vs frequency (from load7 <-> load6/8)
KNOT_F = (0.0, 900.0, 1250.0, 2000.0, 3300.0, 5900.0, 7800.0, 9900.0, 32000.0)
KNOT_A = (0.10, 0.12, 0.35, 0.30, 0.12, 0.15, 0.30, -0.15, 0.0)


def _step(f, fc, width):
    """Raised-cosine 0 -> 1 step of given total width around fc."""
    u = np.clip((f - fc) / width + 0.5, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(math.pi * u)


def _filt(X, H):
    n = X.shape[1]
    Y = np.concatenate([X, X[:, ::-1]], axis=1)        # even extension: no wrap-around discontinuity
    return np.fft.irfft(np.fft.rfft(Y, axis=1) * H, n=2 * n, axis=1)[:, :n]


def _smooth(X, w):
    c = np.cumsum(np.pad(X, ((0, 0), (w // 2 + 1, w - w // 2 - 1)), mode="edge"), axis=1)
    c = np.concatenate([np.zeros((len(X), 1)), c], axis=1)
    return (c[:, w:] - c[:, :-w])[:, 1:X.shape[1] + 1] / w


def _split_emi(X, f, n_iter=40):
    """Split into mechanical part (< 12.5 kHz) and electrical part (isolated sample spikes + HF floor)."""
    n = X.shape[1]
    Hh = _step(f, EMI_CUT, 1000.0)
    k = np.fft.irfft(Hh, n=2 * n)                       # response of a unit spike in the HF band
    L = 24
    ker = np.concatenate([k[-L:], k[:L + 1]])
    R = _filt(X, Hh)
    sg = 1.4826 * np.median(np.abs(R), axis=1)
    P = np.pad(R, ((0, 0), (L, L)))
    spikes = np.zeros_like(X)
    rows = np.arange(len(X))
    off = np.arange(-L, L + 1)
    for _ in range(n_iter):                             # matching pursuit on isolated spikes
        C = np.abs(P[:, L:-L])
        j = C.argmax(axis=1)
        on = C[rows, j] > 4.5 * sg
        if not on.any():
            break
        a = np.where(on, P[rows, j + L] / ker[L], 0.0)
        spikes[rows, j] += a
        P[rows[:, None], j[:, None] + L + off] -= a[:, None] * ker
    Y = X - spikes
    floor = _filt(Y, Hh)
    return Y - floor, spikes, floor


def _events(env, r):
    """Impact centres in an envelope (1 ms-smoothed peaks well above the window's own level)."""
    med = np.median(env)
    p, _ = find_peaks(env, height=1.9 * med, prominence=0.9 * med, distance=110)
    return p


def _time_map(ev, r, start, n_out):
    """Output->input time map: impact instants at (e - start) / r, unit slope while an impact rings."""
    xo, xi = [0.0], [float(start)]
    g = np.diff(ev) / max(r, 1.0) if len(ev) > 1 else np.zeros(0)
    for i, e in enumerate(ev):
        pre = min(45.0, 0.35 * g[i - 1]) if i > 0 else 45.0
        post = min(100.0, 0.5 * g[i]) if i < len(g) else 100.0
        o = (e - start) / r
        for d in (-pre, post):
            if o + d > xo[-1] + 1.0 and e + d > xi[-1]:
                xo.append(o + d)
                xi.append(e + d)
    t_end = 1.2 * n_out
    if xo[-1] < t_end:
        xo.append(t_end)
        xi.append(max(start + r * t_end, xi[-1]))
    return np.array(xo), np.array(xi)


def _wsola(S, G, hop, tol):
    """Batch waveform-similarity overlap-add. S (n, m) input, G (n, n_out) input position of each output sample."""
    n, m = S.shape
    n_out = G.shape[1]
    glen = 2 * hop
    win = 0.5 - 0.5 * np.cos(2 * math.pi * (np.arange(glen) + 0.5) / glen)
    nfr = n_out // hop + 2
    out = np.zeros((n, (nfr + 1) * hop))
    rows = np.arange(n)[:, None]
    idx = np.arange(glen)[None, :]
    lags = np.arange(-tol, tol + 1)
    prev = None
    fold = lambda q: np.where((q % (2 * m)) < m, q % (2 * m), 2 * m - 1 - q % (2 * m))
    for k in range(nfr):
        c = min(max((k - 1) * hop + hop, 0), n_out - 1)                 # centre of the grain in the output
        base = np.rint(G[:, c]).astype(np.int64) - hop + ((k * hop) - c)
        if prev is None:
            pos = base
        else:
            nat = prev + hop                                           # natural continuation
            tgt = S[rows, fold(nat[:, None] + idx[:, :hop])]
            q = fold(base[:, None] - tol + np.arange(hop + 2 * tol)[None, :])
            seg = S[rows, q]
            view = np.lib.stride_tricks.sliding_window_view(seg, hop, axis=1)
            cc = np.einsum("nlh,nh->nl", view, tgt)
            en = np.sqrt(np.einsum("nlh,nlh->nl", view, view)) + 1e-9
            pos = base + lags[(cc / en).argmax(axis=1)]
            keep = np.abs(nat - base) <= tol                            # stay continuous as long as possible
            pos = np.where(keep, nat, pos)
        out[:, k * hop:k * hop + glen] += win * S[rows, fold(pos[:, None] + idx)]
        prev = pos
    return out[:, hop:hop + n_out]


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64)
    n, N = X.shape
    f = np.fft.rfftfreq(2 * N, 1.0 / FS)
    v = float(to_cond["rpm"]) / float(from_cond["rpm"])
    q = float(to_cond["force_n"]) / float(from_cond["force_n"])
    rng = [np.random.RandomState((zlib.crc32(x.astype(np.float32).tobytes()) + 7919 * int(seed)) % (2 ** 32)) for x in X]
    U = np.array([g.rand(5) for g in rng])
    dc = X.mean(axis=1, keepdims=True)                 # sensor offset: independent of the condition
    mech, spikes, floor = _split_emi(X - dc, f)
    # --- excitation strength and spectrum -------------------------------------------------------------
    lv = math.log(v)
    p = 0.4 + 1.1 * U[:, :1]                           # acceleration ~ speed ** p
    b = -0.05 + 0.45 * U[:, 1:2]                       # longer contact pulses: high modes weaken more
    oct_ = np.log2(np.clip(f, 500.0, EMI_CUT) / 3500.0)
    gains = lv * (p + b * oct_) + math.log(q) * np.interp(f, KNOT_F, KNOT_A)
    change = min(1.0, abs(lv) / math.log(5 / 3) + 0.35 * abs(math.log(q)))
    kn = np.array([g.randn(9) for g in rng]) * 0.28 * (0.15 + change)   # unmodelled transmission changes
    lf = np.log(np.maximum(f, 200.0))
    kx = np.log(np.geomspace(200.0, 14000.0, 9))
    gains = gains + np.array([np.interp(lf, kx, kk) for kk in kn])
    mech = _filt(mech, np.exp(gains))
    # --- event-synchronous time stretch ---------------------------------------------------------------
    r = v * (1.0 + (0.01 * (2 * U[:, 2] - 1) if abs(lv) > 1e-9 else 0.0 * U[:, 2]))   # slip
    start = np.where(r < 1, U[:, 3] * N * (1 - np.minimum(r, 1.0)), 0.0)
    hi = _step(f, 1000.0, 400.0)
    env = np.sqrt(_smooth(_filt(mech, hi) ** 2, 64))
    G = np.empty((n, N))
    t = np.arange(N, dtype=np.float64)
    for i in range(n):
        ev = _events(env[i], r[i])
        ev = ev[ev > start[i] - 200]
        xo, xi = _time_map(ev, r[i], start[i], N)
        G[i] = np.interp(t, xo, xi)
    s = q ** WARP_EXP
    low = 1.0 - _step(f, LF_CUT, 300.0)
    if abs(s - 1.0) > 1e-3:
        Hw = _step(f, WARP_LO, 600.0) * (1.0 - _step(f, WARP_HI, 900.0))
    else:
        Hw = None
    Hu = 1.0 - low - (0.0 if Hw is None else Hw)
    if abs(lv) > 1e-9:
        Y = _wsola(_filt(mech, Hu), G, 80, 40)
        L = _filt(mech, low)
        Ls = _wsola(L, G, 320, 100)                    # structural LF modes: frequency kept
        for i in np.nonzero(U[:, 4] < 0.5)[0]:         # or kinematic pulses: the whole shape dilates
            z = start[i] + r[i] * t
            z = np.where(z > N - 1, 2 * (N - 1) - z, z)
            Ls[i] = np.interp(z, t, L[i])
        Y = Y + Ls
    else:
        Y = _filt(mech, 1.0 - (0.0 if Hw is None else Hw))
    if Hw is not None:                                 # stiffer contact: modes move up by s, time scale kept
        W = _filt(mech, Hw)
        m = int(N / s)
        W = np.stack([np.interp(np.arange(m) * s, t, w) for w in W]) if m > 1 else W
        Y = Y + _wsola(W, G / s, 80, 40)
    # --- electrical interference and noise floor: same time axis, amplitude not driven by speed ---------
    e = np.exp(0.25 * np.array([g.randn() for g in rng]))[:, None] if change > 0 else 1.0
    g0 = math.exp(lv * 0.95)
    if g0 < 1.0:                                       # part of the white floor below 12.5 kHz was scaled down
        loc = np.sqrt(_smooth(floor ** 2, 129)) * math.sqrt(FS / 2 / (FS / 2 - EMI_CUT) * (1 - g0 * g0))
        wn = np.stack([g.randn(N) for g in rng]) * loc
        floor = floor + _filt(wn, 1.0 - _step(f, EMI_CUT, 1000.0))
    Y = Y + e * (spikes + floor) + dc
    return Y.astype(np.float32)
