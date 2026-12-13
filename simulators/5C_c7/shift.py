"""Physics simulator of a working-condition change (speed / torque / radial force) for PU bearing vibration windows.

window = DC offset + converter EMI (broadband, not mechanical) + mechanical vibration (resonances < ~14 kHz)
Only the mechanical part is changed: event-preserving time stretch (impact repetition slows, resonances and ring-down
do not move), speed power-law amplitude, force-dependent resonance gains / contact-stiffness detuning.
"""
import math
import zlib
import numpy as np
from scipy import signal

FS = 64000.0
N = 3200
HOP, WIN = 32, 128
# dB change of mechanical power per decade of radial force (class-mean of load7 <-> load8 spectra, shrunk)
F_KNOT = np.array([0.0, 600.0, 1100.0, 1700.0, 2250.0, 3000.0, 3600.0, 4800.0, 5800.0, 7000.0, 7800.0, 8700.0, 9800.0, 11500.0, 32000.0])
F_GAIN = np.array([0.0, 1.0, 7.0, 4.5, -3.0, 3.0, 4.5, -0.5, 4.5, 3.0, 6.0, 0.0, -1.5, -1.5, 0.0])
DETUNE = 0.035          # contact-controlled modes (2.6-7 kHz) : f ~ F^DETUNE
F_OCT = math.log2(3000.0)


def _split(x):
    """Time-frequency Wiener split: the >16 kHz band holds only EMI; EMI is broadband, so its flat density is removed below."""
    _, _, S = signal.stft(x, FS, nperseg=WIN, noverlap=WIN - HOP, axis=-1)
    f = np.fft.rfftfreq(WIN, 1.0 / FS)
    p = np.abs(S) ** 2
    hf = (f > 16000.0) & (f < 31000.0)
    emi = p[:, hf].mean(1, keepdims=True)
    mask = np.clip(1.0 - 1.3 * emi / np.maximum(p, 1e-20), 0.0, 1.0)
    mask *= (1.0 / (1.0 + (f / 14500.0) ** 16))[None, :, None]
    _, m = signal.istft(S * mask, FS, nperseg=WIN, noverlap=WIN - HOP)
    m = m[:, :x.shape[1]]
    return m, x - m


def _events(m):
    """Boolean mask of the impact responses (these keep their own time scale)."""
    e = np.sqrt(np.convolve(m * m, np.ones(32) / 32.0, 'same'))
    med = np.median(e)
    for th in (2.2, 2.7, 3.3, 4.0, 5.0):
        hot = e > th * med
        if not hot.any():
            return hot
        k = np.zeros(161)
        k[:33] = 0.0
        k[48:] = 1.0                                   # grows 0.5 ms before ... 1 ms after the hot zone
        ev = np.convolve(hot.astype(float), k, 'same') > 0.5
        if ev.mean() < 0.4:
            return ev
    return np.zeros(len(m), bool)


def _time_map(ev, r, rng):
    """Source position of each output sample; source advances at rate 1 in events, slower in the gaps, mean rate r.
    Also returns, per output sample, whether it lies in an event and (for gaps) the source interval free of events."""
    ev = ev.copy()
    edges = np.flatnonzero(np.diff(np.concatenate([[1], ev.astype(int), [1]])))      # gap starts / ends
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 200 and a > 0 and b < N:            # merge events separated by a very short gap
            ev[a:b] = True
    fe = ev.mean()
    if 1.0 / r - fe < 0.15 or fe > 0.6:
        ev, fe = np.zeros(N, bool), 0.0
    q = (1.0 - fe) / (1.0 / r - fe)
    t = np.concatenate([[0.0], np.cumsum(np.where(ev, 1.0, 1.0 / q))])
    total = t[-1]
    start = rng.uniform(0.0, max(total - N, 0.0))
    to = (start + np.arange(N + 1024)) % total
    pos = np.minimum(np.interp(to, t, np.arange(N + 1)), N - 1.0)
    lo, hi = np.zeros(N), np.full(N, float(N))         # event-free source interval around each source sample
    d = np.diff(np.concatenate([[0], ev.astype(int), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        lo[b:] = b
        hi[:a] = np.minimum(hi[:a], a)
    k = pos.astype(int)
    return pos, ev[k], lo[k], hi[k]


def _wsola(x, tm, tol=96, L=256):
    """Overlap-add re-timing: events are copied rigidly, gaps are built from similar grains of the same gap."""
    pos, rigid, glo, ghi = tm
    H, n = L // 2, len(x)
    fac = n / N                                        # x may be a resampled (kinematically slowed) track
    xp = np.concatenate([x, x, x])
    w = np.hanning(L + 1)[:L]
    out = np.zeros(N + 4 * L)
    prev = None
    anchor = None                                      # (output sample, source sample) of the current event start
    for k in range((N + L) // H + 1):
        o = k * H
        inside = np.flatnonzero(rigid[o:o + L])
        if len(inside):
            e = o + inside[0]
            if anchor is None or (inside[0] > 0 and not rigid[o:e].any()):
                anchor = (e, fac * pos[e])
            c = int(round(anchor[1])) + o - anchor[0]
        else:
            anchor = None
            a, b = int(fac * glo[o]), max(int(fac * ghi[o]) - L, int(fac * glo[o]))
            c = int(np.clip(round(fac * pos[o]), a, b))
            if prev is not None:
                s0, s1 = max(c - tol, a), min(c + tol, b)
                if s1 - s0 > 8:
                    seg, ref = xp[n + s0:n + s1 + H], xp[prev + H:prev + H + H]
                    cc = np.correlate(seg, ref, 'valid')
                    en = np.convolve(seg * seg, np.ones(H), 'valid')
                    c = s0 + int(np.argmax(cc / np.sqrt(en + 1e-9)))
        c = int(np.clip(c + n, 0, 2 * n - 1))
        out[o:o + L] += w * xp[c:c + L]
        prev = c
    return out[H:H + N]


def _resample_loop(x, fac):
    """Play x at `fac` times the frequency, keep N samples (circular)."""
    y = signal.resample(x, max(int(round(len(x) / fac)), 64))
    return np.tile(y, int(math.ceil(N / len(y))))[:N]


def _stretch(m, r, rng):
    tm = _time_map(_events(m), r, rng)
    if rng.random() < 0.5:
        return _wsola(m, tm)
    u = rng.uniform(0.0, 1.0)                          # part of the LF roll-over pulse is kinematic: slowed with speed
    lp = 1.0 / (1.0 + (np.fft.rfftfreq(N, 1.0 / FS) / 950.0) ** 8)
    lo = np.fft.irfft(np.fft.rfft(m) * lp, N)
    return _wsola(m - lo, tm) + _wsola(signal.resample(lo, int(round(N * r ** (-u)))), tm, 200, 512)


def _one(m, emi, r, fr, rng):
    speed = abs(math.log(r)) > 0.02
    force = abs(math.log(fr)) > 0.02
    f = np.fft.rfftfreq(N, 1.0 / FS)
    if speed:
        m = _stretch(m, r * rng.uniform(0.985, 1.015), rng)
    if force:
        M = np.fft.rfft(m)
        bp = 1.0 / (1.0 + (f / 7000.0) ** 24) * (1.0 - 1.0 / (1.0 + (f / 2500.0) ** 12))
        mid = _resample_loop(np.fft.irfft(M * bp, N), fr ** (DETUNE * rng.uniform(0.6, 1.4)))
        m = np.fft.irfft(M * (1.0 - bp), N) + mid
    db = np.interp(f, F_KNOT, F_GAIN) * math.log10(fr) * 1.0 * rng.uniform(0.7, 1.4)
    if speed:
        # velocity power law: impact momentum ~ v (exponent 1); kinematic-duration impacts and roughness give more at HF
        a = rng.uniform(0.6, 1.6) + rng.uniform(-0.1, 0.3) * (np.log2(np.maximum(f, 200.0)) - F_OCT)
        db = db + 20.0 * np.clip(a, 0.2, 2.4) * math.log10(r)
    sd = 2.0 if speed else (1.2 if force else 0.5)
    db = db + np.interp(f, F_KNOT, rng.normal(0.0, sd, len(F_KNOT)))
    m = np.fft.irfft(np.fft.rfft(m) * 10.0 ** (db / 20.0), N)
    if speed:
        if rng.random() < 0.5:                         # converter burst pattern: fixed or tied to speed
            emi = _wsola(emi, _time_map(np.zeros(N, bool), r, rng), 16)
        emi = emi * 10.0 ** (rng.normal(0.0, 1.0) / 20.0)
    return m + emi


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    r = float(to_cond['rpm']) / float(from_cond['rpm'])
    fr = float(to_cond['force_n']) / float(from_cond['force_n'])
    Y = np.empty((len(X), N), np.float32)
    for b in range(0, len(X), 64):
        x = X[b:b + 64].astype(np.float64)
        dc = x.mean(1, keepdims=True)
        m, emi = _split(x - dc)
        for i in range(len(x)):
            rng = np.random.default_rng([int(seed) & 0xffffffff, zlib.crc32(X[b + i].tobytes())])
            Y[b + i] = _one(m[i], emi[i], r, fr, rng) + dc[i, 0]
    return Y
