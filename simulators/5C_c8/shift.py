"""Working-condition simulator for rolling-bearing vibration (speed, load). See NOTES.md."""
import math
import numpy as np

FS = 64000.0
N = 3200
F_NOISE = 14000.0        # above this only the electrical spikes and the white sensor floor remain
UP = 4                   # band-signal oversampling for fractional reads

# ---- fitted on the load8 <-> load7 pair (1000 N <-> 100 N)
FORCE_AMP = 0.13         # mechanical amplitude ~ F^0.13 (median over classes, spikes removed first)
FORCE_F_MID = 0.055      # 3-4 kHz mode: f ~ F^0.055 (contact stiffness)
FORCE_F_HIGH = 0.006     # 6-10 kHz modes hardly move
# ---- physics priors for speed (ratio s = rpm_to / rpm_from)
SPEED_AMP = (0.7, 1.8)   # impulse response ~ v^1, rolling noise ~ v^1.5, kinematic path ~ v^2
KIN_F = (0.0, 0.8)       # low-band (<1.1 kHz) pulse shape: f ~ s^k, k=1 kinematic, 0 structural


def _rng(x, seed):
    b = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    w = np.arange(1, len(b) + 1, dtype=np.uint64) * np.uint64(2654435761)
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int((b * w).sum()) & 0xFFFFFFFF])


def _ext(x, p=400):
    """Odd extension with taper so that FFT filtering has no wrap-around edge."""
    n = x.shape[1]
    L, R = 2 * x[:, :1] - x[:, p:0:-1], 2 * x[:, -1:] - x[:, -2:-p - 2:-1]
    t = 0.5 - 0.5 * np.cos(np.pi * (np.arange(p) + 0.5) / p)
    return np.concatenate([L * t, x, R * t[::-1]], 1), p


def _split_spikes(x, iters=30):
    """x = mechanical(<14 kHz) + floor + s, with s a train of single-sample electrical spikes.
    s is recovered from the >14 kHz band alone (sparse deconvolution, iterative thresholding)."""
    e, p = _ext(x)
    f = np.fft.rfftfreq(e.shape[1], 1 / FS)
    H = 1 / (1 + np.exp(-(f - F_NOISE) / 200.0))
    h = np.fft.irfft(np.fft.rfft(e, axis=1) * H, e.shape[1], axis=1)
    sig = np.median(np.abs(h), axis=1, keepdims=True) / 0.6745 + 1e-9
    s = np.zeros_like(e)
    mu = 1 / H.mean()
    for i in range(iters):
        r = h - np.fft.irfft(np.fft.rfft(s, axis=1) * H, e.shape[1], axis=1)
        z = s + r * (mu if i < 5 else 1.2)
        th = sig * (4 + 8 * math.exp(-i / 6.0))
        s = np.where(np.abs(z) > th, z, 0.0)
    r = h - np.fft.irfft(np.fft.rfft(s, axis=1) * H, e.shape[1], axis=1)
    floor = 1.4826 * np.median(np.abs(r[:, p:p + x.shape[1]]), axis=1) / math.sqrt(H.mean())
    return s[:, p:p + x.shape[1]], floor


def _bands(m):
    """Low / mid / high structural bands (complementary) and the >14 kHz remainder."""
    e, p = _ext(m)
    n = e.shape[1]
    f = np.fft.rfftfreq(n, 1 / FS)
    F = np.fft.rfft(e, axis=1)
    st = [1 / (1 + np.exp(-(f - c) / w)) for c, w in ((1050.0, 80.0), (4700.0, 250.0), (F_NOISE, 200.0))]
    masks = [1 - st[0], st[0] * (1 - st[1]), st[1] * (1 - st[2])]
    up = [np.fft.irfft(F * k, n * UP, axis=1)[:, p * UP:(p + N) * UP] * UP for k in masks]
    rest = np.fft.irfft(F * st[2], n, axis=1)[:, p:p + N]
    return up, rest


def _read(u, pos):
    """Fractional read of the oversampled band signal u (n, N*UP) at positions pos (n, ...)."""
    q = np.abs(pos) * UP
    top = u.shape[1] - 2
    q = np.where(q > top, 2 * top - q, q)
    q = np.clip(q, 0, top)
    i = q.astype(np.int64)
    a = q - i
    k = i.reshape(len(u), -1)
    v0 = np.take_along_axis(u, k, 1).reshape(i.shape)
    v1 = np.take_along_axis(u, k + 1, 1).reshape(i.shape)
    return v0 + (v1 - v0) * a


def _near(u, pos):
    """Nearest-sample read (on the 4x grid), for the similarity search."""
    i = np.rint(np.abs(pos) * UP).astype(np.int64)
    top = u.shape[1] - 2
    i = np.clip(np.where(i > top, 2 * top - i, i), 0, top)
    i += (np.arange(len(u)) * u.shape[1]).reshape((-1,) + (1,) * (i.ndim - 1))
    return u.ravel()[i]


def _wsola(u, tau, r, G, D, dstep, step):
    """Re-time band signal: output time t reads input time tau(t); waveform inside a grain is read at rate r
    (frequency factor), so resonances stay at r*f while events follow tau."""
    n, hop = len(u), G // 2
    win = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(G) + 0.5) / G)
    out = np.zeros((n, N + 2 * G), dtype=np.float64)
    u = u.astype(np.float32)
    j = np.arange(G) - hop
    jc = np.arange(-hop, hop, step)
    dl = np.arange(-D, D + 1, dstep)
    prev = None
    for k in range(N // hop + 2):
        c = k * hop
        p0 = tau[:, min(c, N - 1)]
        if prev is None:
            p = p0
        else:
            nat = prev + hop * r                                  # seamless continuation
            d0 = nat - p0
            near = np.abs(d0) <= D
            p = nat.copy()
            a = np.nonzero(~near)[0]
            if len(a):
                ua = u[a]
                ref = _near(ua, nat[a, None] + jc * r[a, None])
                cand = p0[a, None] + dl
                g = _near(ua, cand[:, :, None] + jc * r[a, None, None])
                cc = np.einsum("ijk,ik->ij", g, ref) / np.sqrt(np.einsum("ijk,ijk->ij", g, g) + 1e-9)
                p[a] = np.take_along_axis(cand, cc.argmax(1)[:, None], 1)[:, 0]
        out[:, c:c + G] += _read(u, p[:, None] + j * r[:, None]) * win
        prev = p
    return out[:, hop:hop + N]


def _time_map(mech, s, start, hold):
    """tau(t): crop of s*N input samples spread over N output samples.  Impacts (high envelope) keep their natural
    duration, the gaps between them take the stretch."""
    n = len(mech)
    k = np.ones(24) / 24
    e = np.stack([np.convolve(v, k, "same") for v in mech ** 2])
    med = np.median(e, axis=1, keepdims=True) + 1e-12
    v = (med / (med + e)) ** hold[:, None]
    L = int(round(s * N))
    idx = (start[:, None] + np.arange(L)) % (2 * N)
    idx = np.where(idx >= N, 2 * N - 1 - idx, idx)
    vc = np.take_along_axis(v, idx, 1)
    q = 1 + (1 / s - 1) * vc / vc.mean(1, keepdims=True)
    q = np.maximum(q, 0.15)
    t = np.cumsum(q, 1)
    t = t / t[:, -1:] * N
    return np.stack([np.interp(np.arange(N), t[i], start[i] + np.arange(L)) for i in range(n)])


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64).reshape(-1, N)
    if len(X) > 100:
        return np.concatenate([transform(X[i:i + 100], from_cond, to_cond, seed) for i in range(0, len(X), 100)])
    s = float(to_cond["rpm"]) / float(from_cond["rpm"])
    lf = math.log(float(to_cond["force_n"]) / float(from_cond["force_n"]))
    ls = math.log(s)
    dS, dF = min(abs(ls) / 0.51, 2.0), min(abs(lf) / 0.92, 2.0)     # size of the change (1 = the known ones)
    n = len(X)
    rn = [_rng(x, seed) for x in X]
    U = lambda a, b: np.array([g.uniform(a, b) for g in rn])
    Z = lambda k: np.stack([g.standard_normal(k) for g in rn])

    dc = X.mean(1, keepdims=True)
    x = X - dc
    spk, floor = _split_spikes(x)
    mech = x - spk
    up, rest = _bands(mech)

    # ---- kinematics: event spacing x 1/s, resonances fixed
    change = abs(ls) > 1e-6
    start = np.floor(U(0.0, 1.0) * max(N * (1 - s), 0.0))
    hold = U(0.3, 2.0)
    body = sum(u[:, ::UP] for u in up)
    tau = _time_map(body, s, start.astype(np.int64), hold) if change else np.tile(np.arange(N, dtype=float), (n, 1))
    r_low = np.exp(ls * U(*KIN_F))
    jit = Z(2) * 0.01 * max(dS, dF)
    r_mid = np.exp(FORCE_F_MID * lf + jit[:, 0])
    r_high = np.exp(FORCE_F_HIGH * lf + jit[:, 1] * 0.4)
    y = [_wsola(up[0], tau, r_low, 512, 64, 4, 8), _wsola(up[1], tau, r_mid, 160, 20, 2, 4),
         _wsola(up[2], tau, r_high, 128, 8, 1, 2)]

    # ---- amplitude: speed / force laws, smooth spectral uncertainty that grows with the change
    g_all = SPEED_AMP[0] + (SPEED_AMP[1] - SPEED_AMP[0]) * U(0.0, 1.0)
    lg = ls * g_all + lf * FORCE_AMP * (1 + 0.5 * Z(1)[:, 0])
    tilt = U(-0.2, 0.5) * ls                                        # slower -> softer pulses, less high frequency
    f = np.fft.rfftfreq(N, 1 / FS)
    lx = np.log(np.maximum(f, 100.0) / 100.0)
    knots = np.linspace(0, math.log(160.0), 12)
    eq = np.stack([np.interp(lx, knots, z) for z in Z(12)]) * math.hypot(0.45 * dS, 0.60 * dF)
    gain = np.exp(np.clip(lg[:, None] + tilt[:, None] * np.log(np.maximum(f, 300.0) / 3000.0) + eq, -3, 3))
    Y = np.fft.rfft(sum(y), axis=1) * gain
    # the sensor floor does not scale with the machine: give back what the gain removed
    w = np.fft.rfft(Z(N), axis=1) * floor[:, None]
    Y += w * np.sqrt(np.clip(1 - gain ** 2, 0, None)) * (f < F_NOISE)
    out = np.fft.irfft(Y, N, axis=1) + rest

    # ---- electrical spikes: amplitude and floor constant; rate fixed (inverter) or partly speed-locked
    if change:
        lock = U(0.0, 1.0)
        sp = np.zeros_like(spk)
        for i in range(n):
            z = s if lock[i] < 0.5 else 1.0
            ix = np.nonzero(spk[i])[0]
            t = np.round((ix - start[i] * (z != 1.0)) / z).astype(np.int64)
            ok = (t >= 0) & (t < N)
            np.add.at(sp[i], t[ok], spk[i][ix[ok]])
        spk = sp * np.exp(0.15 * min(dS, 1.0) * Z(1))
    return (out + spk + dc).astype(np.float32)
