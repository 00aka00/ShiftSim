"""Physics simulator of a working-condition change (speed / torque / radial force) for PU bearing vibration.
x(t) = mechanical part (impacts -> fixed structural resonances) + electrical interference (white, bursty, condition-independent)."""
import math
import numpy as np
from scipy import signal

FS, N = 64000, 3200
NPS, HOP = 64, 16            # STFT used to split mechanics / interference
F_EMI = 14000.0              # above this frequency the record is interference only
GR, GH, SR = 192, 96, 48     # WSOLA grain, hop, search radius
# force response of the mechanical part: log-gain exponents (gain = (F2/F1)^e) at these frequencies, fitted on load7 -> load8
F_KNOT = np.array([0.0, 1000.0, 3500.0, 6500.0, 10000.0, 14000.0, 32000.0])
E_FORCE = np.array([0.24, 0.24, 0.13, 0.25, -0.2, -0.2, -0.2])
E_SPREAD = np.array([0.3, 0.3, 0.3, 0.3, 0.4, 0.4, 0.4])   # spread of these exponents between bearings
K_RES = 0.043                # contact resonances move as (F2/F1)^K_RES (3160->3300, 5660->5900 Hz)


def _rngs(X, fc, tc, seed):
    c = [int(round(float(d[k]) * 10)) & 0x7FFFFFFF for d in (fc, tc) for k in ("rpm", "torque_nm", "force_n")]
    h = (np.ascontiguousarray(X, np.float32).view(np.uint32).astype(np.uint64) * np.arange(1, N + 1, dtype=np.uint64)).sum(1)
    return [np.random.default_rng([int(seed) & 0x7FFFFFFF, int(v)] + c) for v in h]


def split(X):
    """Wiener split. The interference is white (0-32 kHz), so its instantaneous PSD is read off the band above 14 kHz."""
    f, _, Z = signal.stft(X, FS, nperseg=NPS, noverlap=NPS - HOP, axis=1)
    P = np.abs(Z) ** 2
    e = P[:, (f > F_EMI) & (f < 31000)].mean(1)[:, None, :]
    S = signal.convolve(P, np.ones((1, 3, 3)) / 9, mode="same")
    G = np.maximum(1 - 1.8 * e / np.maximum(S, 1e-20), 0.0)   # over-subtraction: keeps noise fluctuations out of m
    G[:, f > F_EMI] = 0.0
    _, m = signal.istft(Z * G, FS, nperseg=NPS, noverlap=NPS - HOP, time_axis=2, freq_axis=1)
    m = m[:, :N]
    return m, X - m


def lowpass(X, fc):
    f = np.fft.rfftfreq(X.shape[1], 1 / FS)
    return np.fft.irfft(np.fft.rfft(X) / (1 + (f / fc) ** 8), X.shape[1])


def time_map(m, s, power, u):
    """Monotone map out-sample -> in-sample (n, N): mean stretch s, but ~1 while an impact rings (resonance and
    decay do not slow down), the surplus is put into the quiet gaps. power=0 gives a uniform stretch."""
    n = len(m)
    env = np.abs(signal.hilbert(m, axis=1))
    env = signal.fftconvolve(env, np.exp(-np.arange(400) / 80.0)[None], axes=1)[:, :N]   # hold over the ring-down
    env /= np.maximum(np.median(env, 1, keepdims=True), 1e-12)
    q = 1.0 / (1.0 + (env / 1.5) ** 4) ** power[:, None]
    loc = 1.0 + (s - 1.0) * q / q.mean(1, keepdims=True)
    loc = np.clip(loc, 0.25 * min(s, 1.0), 2.5 * max(s, 1.0))
    loc *= s / loc.mean(1, keepdims=True)
    reps = int(math.ceil(1.0 / s)) + 1 if s < 1 else 1
    loc = np.tile(loc, (1, reps))
    out = np.zeros((n, N))
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(loc, 1)], 1)
    for i in range(n):
        off = u[i] * max(cum[i, -1] - N, 0.0)
        out[i] = np.interp(np.arange(N) + off, cum[i], np.arange(cum.shape[1]))
    return out


def wsola(x, tau):
    """Waveform-similarity overlap-add along the map tau: time scale changes, spectrum / resonances stay."""
    n = len(x)
    L = int(math.ceil(tau.max())) + 1
    if L > N + 1:
        x = np.tile(x, (1, int(math.ceil(L / N))))
    pad = GR + SR + GH
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    M = xp.shape[1]
    w = signal.get_window("hann", GR)
    out, K = np.zeros((n, N + 2 * GR)), np.arange(-SR, SR + 1, 2)
    cw = 1e-4 * (K / SR) ** 2
    rows = np.arange(n)[:, None]
    prev, g = None, np.arange(GR)
    for j in range((N + GR) // GH + 1):
        cen = min(j * GH, N - 1)
        base = np.clip(np.round(tau[:, cen]).astype(int) - GR // 2 + pad, SR, M - GR - SR - 1)
        if prev is not None:
            nat = np.minimum(prev + GH, M - GR)
            ref = xp[rows, nat[:, None] + g]
            idx = base[:, None] + np.arange(-SR, SR + GR)
            seg = xp[rows, idx]
            cand = np.lib.stride_tricks.sliding_window_view(seg, GR, axis=1)[:, ::2]
            num = np.einsum("nkg,ng->nk", cand, ref)
            den = np.sqrt(np.einsum("nkg,nkg->nk", cand, cand) * (ref ** 2).sum(1, keepdims=True)) + 1e-12
            base = base + K[np.argmax(num / den - cw, axis=1)]
            near = np.abs(nat - (base - 0)) <= 2            # exact continuation when possible
            base = np.where(near, nat, base)
        a = j * GH
        out[:, a:a + GR] += w * xp[rows, base[:, None] + g]
        prev = base
    return out[:, GR // 2:GR // 2 + N]


def resample_map(x, tau):
    L = int(math.ceil(tau.max())) + 2
    if L > N + 1:
        x = np.tile(x, (1, int(math.ceil(L / N))))
    t = np.arange(x.shape[1])
    return np.stack([np.interp(tau[i], t, x[i]) for i in range(len(x))])


def _block(X, fc, tc, seed):
    R = _rngs(X, fc, tc, seed)
    n = len(X)
    U = np.stack([r.random(8) for r in R])
    Gs = np.stack([r.standard_normal(2 * len(F_KNOT) + 4) for r in R])
    s = float(fc["rpm"]) / float(tc["rpm"])                      # time scale of all kinematics
    fr = float(tc["force_n"]) / float(fc["force_n"])
    tr = float(tc["torque_nm"]) / max(float(fc["torque_nm"]), 1e-3)
    ls, lf = math.log(s), math.log(fr)
    mean = X.mean(1, keepdims=True)
    m, e = split(X - mean)
    spd = abs(ls) > 1e-3
    if spd:
        uni = U[:, 0] < 0.35                                     # geometry-driven (spall traverse) vs resonance-driven
        tau = time_map(m, s, np.where(uni, 0.0, 0.4 + 0.8 * U[:, 1]), U[:, 2])
        lo = lowpass(m, 1100.0)
        hi_in = np.where(uni[:, None], m - lo, m)
        y = wsola(hi_in, tau)
        if uni.any():
            y[uni] += resample_map(lo[uni], tau[uni])
        mv = U[:, 3] < 0.3                                       # interference timing: mostly independent of speed
        if mv.any():
            e = e.copy()
            e[mv] = wsola(e[mv], time_map(e[mv], s, np.full(int(mv.sum()), 0.6), U[mv, 2]))
        m = y
    # gains: force response, impact severity ~ speed^alpha, faster loss at high frequency, unknown transmission
    f = np.fft.rfftfreq(N, 1 / FS)
    k = len(F_KNOT)
    lg = lf * (E_FORCE + E_SPREAD * Gs[:, :k]) + 0.02 * math.log(max(tr, 1e-3)) * Gs[:, -1:]
    if spd:
        alpha = 1.2 + 0.25 * np.clip(Gs[:, -2:-1], -2, 2)
        octv = np.clip(np.log2(np.maximum(F_KNOT, 300.0) / 3500.0), -2, 2)
        lg = lg - ls * (alpha + 0.12 * octv) + 0.2 * abs(ls) * Gs[:, k:2 * k]
    # resonance shift by contact stiffness: frequency axis scaled for the mechanical part above 2.5 kHz
    M = np.fft.rfft(m)
    H = np.stack([np.interp(f, F_KNOT, g) for g in lg])
    m = np.fft.irfft(M * np.exp(H), N)
    wf = math.exp(K_RES * lf)
    if abs(wf - 1) > 1e-4:
        lo = lowpass(m, 2200.0)
        hi = m - lo
        t = np.arange(N, dtype=float)
        up = signal.resample(hi, 4 * N, axis=1)
        tt = np.arange(4 * N) / 4.0
        z = np.zeros_like(hi)
        for i in range(n):                                       # local pitch shift: grains keep their positions
            c = math.exp(lf * K_RES * (1 + 0.3 * Gs[i, -3]))
            for a in (0, 1):
                g0 = np.floor((t + a * 128) / 256) * 256 - a * 128
                cen = g0 + 128
                wn = np.sin(np.pi * (t - g0) / 256) ** 2
                z[i] += wn * np.interp(cen + (t - cen) * c, tt, up[i])
        m = lo + z
    if spd:
        e = e * np.exp(0.08 * Gs[:, -4:-3])
    return (mean + m + e).astype(np.float32)


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return np.zeros((0, N), np.float32)
    return np.concatenate([_block(X[i:i + 200], from_cond, to_cond, seed) for i in range(0, len(X), 200)])
