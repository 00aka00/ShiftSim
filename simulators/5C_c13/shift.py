"""Physics simulator of a working-condition change (PU bearing rig vibration, 64 kHz, 3200-sample windows).

x = mechanical part + electrical interference.  Only the mechanical part follows the working condition:
 1 the train of events is slowed down / sped up by rpm_from/rpm_to while each ring-down keeps its own time scale
   (transient-preserving WSOLA: resonance frequencies and decay stay put, repetition + modulation rates move);
 2 amplitude follows speed as a power law, slightly steeper at high frequency (softer contact pulses when slow)
   and slightly steeper for impacts than for background;
 3 radial force changes the transmission path: smooth dB curve fitted as class-mean of load8 - load7;
 4 the white, bursty interference floor (seen above 13 kHz, same in every condition) keeps time and level.
"""
import math
import zlib
import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, sosfiltfilt

FS, N = 64000, 3200
WIN, HOP = 128, 32                 # STFT for the mechanical / interference split
F_HF = 13500.0                     # above this only interference is present
FR, HS, SR = 256, 64, 64           # WSOLA frame, synthesis hop, search radius
# Band gain (dB) at 400 N -> 1000 N, 400-Hz bands starting at 200 Hz (mean over the 12 classes)
FORCE_DB = np.array([-.36, 1.59, 3.29, 2.52, 2.13, -1.84, -3.19, .45, 3.27, 1.55, .09, -.11, -.65, -.33, 4., 2.34, .94,
                     .42, 3.15, 4.53, 1.35, -.21, -2.08, -1.35, -1.53, -1.7, -2.71, -2.11, -1.4, .61, .68, 0.])
FORCE_F = 400.0 + 400.0 * np.arange(len(FORCE_DB))
LOG_FORCE = math.log(1000 / 400)


def _rngs(X, seed):
    """One generator per window, from its own bytes + seed (independent of the other windows)."""
    return [np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(x.tobytes())]) for x in X]


def _smooth(e, m):
    k = np.hanning(m + 2)[1:-1]
    k = k / k.sum()
    p = m // 2
    q = np.pad(e, ((0, 0), (p, p)), mode="reflect")
    F = np.fft.rfft(q, axis=1) * np.fft.rfft(k, q.shape[1])
    y = np.fft.irfft(F, q.shape[1], axis=1)
    return y[:, 2 * p - (m % 2 == 0):][:, :e.shape[1]]


def _split(x):
    """Wiener split: the PSD above F_HF measures the (white) interference of every 2 ms frame."""
    q = np.pad(x, ((0, 0), (WIN, WIN)), mode="reflect")
    nf = (q.shape[1] - WIN) // HOP + 1
    idx = np.arange(nf)[:, None] * HOP + np.arange(WIN)[None]
    w = np.sin(np.pi * (np.arange(WIN) + .5) / WIN)
    Z = np.fft.rfft(q[:, idx] * w, axis=2)
    P = np.abs(Z) ** 2
    f = np.fft.rfftfreq(WIN, 1 / FS)
    noise = P[:, :, f > F_HF].mean(2, keepdims=True)
    S = P.copy()
    S[:, 1:-1] += .5 * (P[:, 2:] + P[:, :-2])
    S[:, 1:-1] /= 2
    M = np.clip(1 - noise / np.maximum(S, 1e-20), 0, 1)
    M *= np.clip((F_HF - f) / 1000, 0, 1)
    Zm = np.fft.irfft(Z * M, WIN, axis=2) * w
    y, g = np.zeros_like(q), np.zeros(q.shape[1])
    for j in range(nf):
        y[:, j * HOP:j * HOP + WIN] += Zm[:, j]
        g[j * HOP:j * HOP + WIN] += w ** 2
    m = y[:, WIN:WIN + x.shape[1]] / np.maximum(g[WIN:WIN + x.shape[1]], 1e-6)
    return m, x - m


def _stretch(m, ratio, start):
    """Slow down the event train by `ratio` (>1 slower) at constant resonance frequencies."""
    n = len(m)
    need = int(math.ceil(N / ratio)) + FR + 2 * SR
    reps = int(math.ceil((need + N) / N)) + 1
    env = _smooth(np.abs(m), 64)
    med = np.median(env, axis=1, keepdims=True) + 1e-9
    v = 1 / (1 + (env / (2 * med)) ** 4)                      # 1 in the background, 0 inside an impact
    v = minimum_filter1d(v, FR + 1, axis=1, mode="nearest")   # keep every frame that touches an impact
    ext, vext = np.concatenate([m] * reps, 1), np.concatenate([v] * reps, 1)
    rows = np.arange(n)[:, None]
    span = int(round(N / ratio))
    vs = vext[rows, start[:, None] + np.arange(span)]
    slope = 1 + (ratio - 1) * vs / np.maximum(vs.mean(1, keepdims=True), 1e-6)
    slope = np.maximum(slope, .1)
    cum = np.cumsum(slope, axis=1)
    cum *= (N / cum[:, -1])[:, None]
    nfr = N // HS + FR // HS
    tau = np.stack([np.interp(np.arange(nfr) * HS - FR // 2, cum[i], np.arange(span), left=0, right=span - 1) for i in range(n)])
    tau = tau + start[:, None]
    w = np.hanning(FR + 1)[:FR]
    out, g = np.zeros((n, N + 2 * FR)), np.zeros(N + 2 * FR)
    L = ext.shape[1]
    pos = np.clip(np.round(tau[:, 0]).astype(int) - FR // 2, SR, L - FR - 2 * SR)
    for j in range(nfr):
        if j:
            base = np.clip(np.round(tau[:, j]).astype(int) - FR // 2, SR, L - FR - 2 * SR)
            ref = ext[rows, np.minimum(pos + HS, L - FR)[:, None] + np.arange(FR - HS)]
            seg = ext[rows, base[:, None] - SR + np.arange(FR - HS + 2 * SR)]
            nfft = 512
            C = np.fft.irfft(np.fft.rfft(seg, nfft, axis=1) * np.conj(np.fft.rfft(ref, nfft, axis=1)), nfft, axis=1)[:, :2 * SR + 1]
            c2 = np.cumsum(np.pad(seg ** 2, ((0, 0), (1, 0))), axis=1)
            en = c2[:, FR - HS:FR - HS + 2 * SR + 1] - c2[:, :2 * SR + 1]
            pos = base - SR + np.argmax(C / np.sqrt(en + 1e-9), axis=1)
        out[:, j * HS:j * HS + FR] += ext[rows, pos[:, None] + np.arange(FR)] * w
        g[j * HS:j * HS + FR] += w
    # frame centre j*HS maps to j*HS - FR/2 of output time; drop the first FR/2... samples of warm-up
    off = FR // 2 + FR // 2
    return out[:, off:off + N] / np.maximum(g[off:off + N], 1e-3)


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return np.zeros((0, N), np.float32)
    return np.concatenate([_transform(X[i:i + 300], from_cond, to_cond, seed) for i in range(0, len(X), 300)])


def _transform(X, fc, tc, seed):
    R = _rngs(X, seed)
    n = len(X)
    x = X.astype(np.float64)
    dc = x.mean(1, keepdims=True)
    mech, noise = _split(x - dc)
    rs = float(tc["rpm"]) / float(fc["rpm"])
    lf = math.log(max(float(tc["force_n"]), 1.) / max(float(fc["force_n"]), 1.)) / LOG_FORCE
    lq = math.log(max(float(tc["torque_nm"]), 1e-3) / max(float(fc["torque_nm"]), 1e-3))
    big = abs(math.log(rs)) / abs(math.log(.6))
    u = np.array([r.random(8) for r in R])
    z = np.array([r.standard_normal(16) for r in R])
    if big > .02:
        start = (u[:, 0] * N).astype(int) if rs > 1 else (u[:, 0] * (N - N * rs)).astype(int)
        # below 300 Hz: forced shaft-order motion, plain change of time scale
        sos = butter(2, 300, "low", fs=FS, output="sos")
        low = sosfiltfilt(sos, mech, axis=1)
        st = _stretch(mech - low, 1 / rs, start)
        t = np.arange(N) * rs
        lo2 = np.stack([np.interp((t + start[i]) % N, np.arange(N), low[i]) for i in range(n)])
        mech = st + lo2
    # impacts depend on speed a little more steeply than the rolling background
    if big > .02:
        e = _smooth(np.abs(mech), 128)
        e = e / (np.median(e, axis=1, keepdims=True) + 1e-9)
        gam = (.1 + .2 * z[:, :1]) * math.log(rs)
        mech = mech * np.exp(gam * np.clip(np.log(np.maximum(e, .5)), 0, 2))
    # frequency-dependent gain of the mechanical part
    P = N // 2
    q = np.pad(mech, ((0, 0), (P, P)), mode="reflect")
    f = np.fft.rfftfreq(q.shape[1], 1 / FS)
    alpha = .7 + 1.0 * u[:, 1:2]                               # amplitude ~ speed^alpha
    tilt = .2 + .2 * z[:, 1:2]
    logf = np.clip(np.log2(np.maximum(f, 100.) / 4000), -2, 1.5)[None]
    lg = (alpha + tilt * logf) * math.log(rs) * 20 / math.log(10)
    lg = lg + lf * np.interp(f, FORCE_F, FORCE_DB)[None]
    # condition-to-condition scatter of the transmission path (smooth, 1.2 kHz knots)
    sd = math.sqrt(1.5 ** 2 * min(big, 2.) ** 2 + 1.2 ** 2 * min(abs(lf), 2.) ** 2 + .3 ** 2 * min(abs(lq), 2.) ** 2)
    knots = 1200.0 * np.arange(12)
    lg = lg + sd * np.stack([np.interp(f, knots, z[i, 2:14]) for i in range(n)])
    G = 10 ** (lg / 20)
    y = np.fft.irfft(np.fft.rfft(q, axis=1) * G, q.shape[1], axis=1)[:, P:P + N]
    return (y + noise + dc).astype(np.float32)
