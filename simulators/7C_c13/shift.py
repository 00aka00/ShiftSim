"""Physics simulator of a working-condition change (speed / torque / radial force) for PU bearing vibration.
x = v (structural vibration excited by impacts + rolling) + n (sensor / EMI floor, independent of the condition)."""
import math
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, istft, stft

FS, N = 64000.0, 3200
PAD = 640                       # reflect padding against circular wrap of the FFT filters
FLOOR_BAND = (18000.0, 31000.0)  # only sensor / EMI noise lives here
WIN, OVERSUB, SHIFT_HZ = 256, 1.5, 17000.0          # STFT window, noise over-subtraction
# speed law of the vibration power, P ~ rpm^n(f): acceleration of impacts ~ rpm^2, quasi-static low-f part weaker
F_KNOT, N_KNOT = (0.0, 600.0, 1200.0), (1.0, 1.6, 4.0)
SIG_SPEED, SIG_TORQUE, SIG_FORCE = 3.0, 0.45, 2.5   # dB of random modal re-weighting per |ln ratio|
P_FORCE = (-0.2, 0.8)           # amplitude ~ F^p of impacts / rolling noise, p drawn per window
Q_FORCE = 0.25                  # spread of the crest exponent per |ln F ratio| (impact vs background scaling)
WARP_HZ = 1200.0                # below this, modes see the bearing's Hertz stiffness (f ~ F^(1/6) at most)


def _smooth_curve(f, rng, sd):
    """Zero-mean random dB curve, knots every ~0.9 kHz (about one structural mode)."""
    k = np.arange(0.0, 13000.0, 900.0)
    return np.interp(f, k + rng.uniform(0, 900.0), rng.normal(0.0, 1.0, len(k)) * sd)


def _env(v, win):
    return np.sqrt(uniform_filter1d(v * v, win, mode="nearest") + 1e-18)


def _split(x):
    """Time-varying Wiener split. The floor (sensor noise + inverter bursts at a fixed ~100 Hz) is white, so its
    level at every instant is read from the 18-31 kHz band, where there is no structural vibration."""
    f, _, Z = stft(x, FS, nperseg=WIN, noverlap=WIN * 3 // 4, boundary="even")
    P = np.abs(Z) ** 2
    P = uniform_filter1d(uniform_filter1d(P, 3, axis=0, mode="nearest"), 3, axis=1, mode="nearest")
    nt = P[(f > FLOOR_BAND[0]) & (f < FLOOR_BAND[1])].mean(0) + 1e-15
    M = np.clip(1.0 - OVERSUB * nt / (P + 1e-15), 0.0, 1.0)
    M *= np.interp(f, (12000.0, 14500.0), (1.0, 0.0))[:, None]
    _, v = istft(Z * M, FS, nperseg=WIN, noverlap=WIN * 3 // 4, boundary=True)
    v = v[:N] if len(v) >= N else np.pad(v, (0, N - len(v)))
    # floor hidden under the strong modes (it re-appears when they get weaker): the burst-coherent HF floor, moved down
    X = np.fft.rfft(x)
    k = int(SHIFT_HZ * N / FS)
    Y = np.zeros_like(X)
    Y[1:len(X) - k] = X[1 + k:]
    _, _, Zh = stft(np.fft.irfft(Y, N), FS, nperseg=WIN, noverlap=WIN * 3 // 4, boundary="even")
    lack = np.clip(1.0 - (1.0 - M) ** 2 * P / nt, 0.0, 1.0)
    lack *= np.interp(f, (12000.0, 14500.0), (1.0, 0.0))[:, None]
    _, h = istft(Zh * np.sqrt(lack), FS, nperseg=WIN, noverlap=WIN * 3 // 4, boundary=True)
    h = h[:N] if len(h) >= N else np.pad(h, (0, N - len(h)))
    return v, x - v, h


def _respace(v, ratio, rng):
    """Change the impact repetition rate by `ratio`, keeping every impact's ring-down (resonances) unchanged.
    Grains around impacts are re-placed on the new shaft-angle axis; gaps get the window's own rolling background."""
    e = _env(v, 160)
    pk, _ = find_peaks(e, distance=220)
    if len(pk) == 0:
        pk = np.array([N // 2])
    cut = np.concatenate([[0], [a + int(np.argmin(e[a:b])) for a, b in zip(pk[:-1], pk[1:])], [N]])
    # surrogate background: phase-randomised quiet part
    quiet = np.percentile(e, 20)
    F = np.fft.rfft(v)
    b = np.fft.irfft(F * np.exp(1j * rng.uniform(0, 2 * math.pi, len(F))), N)
    b *= quiet / (b.std() + 1e-12)
    turns = int(math.ceil(ratio))
    span = cut[-1]
    y, w2 = np.zeros(N), np.zeros(N)
    off0 = rng.uniform(0.0, max(N * (1.0 / ratio - 1.0), 0.0))     # slow-down: random visible part
    for t in range(turns + 1):
        for j, p in enumerate(pk):
            a, c = int(cut[j]), int(cut[j + 1])
            if ratio > 1.0:     # faster: the next impact arrives earlier, the background must not pile up
                a = max(int(p - (p - a) / ratio) - 20, 0)
                c = min(int(p + (c - p) / ratio) + 20, N)
            q = int(round((p + t * span) / ratio - off0 + rng.normal(0.0, 4.0)))
            s = q - (p - a)
            g = v[a:c].copy()
            m = len(g)
            r = min(40, m // 3)
            w = np.ones(m)
            if r > 1:
                ramp = np.sin(0.5 * math.pi * (np.arange(r) + 0.5) / r)
                w[:r], w[-r:] = ramp, ramp[::-1]
            lo, hi = max(s, 0), min(s + m, N)
            if hi > lo:
                y[lo:hi] += (g * w)[lo - s:hi - s]
                w2[lo:hi] = np.maximum(w2[lo:hi], w[lo - s:hi - s] ** 2)
    y += b * np.sqrt(np.clip(1.0 - w2, 0.0, 1.0))
    return y * (v.std() / (y.std() + 1e-12))


def _one(x, fc, tc, seed):
    key = int(np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64).sum() % np.uint64(2 ** 32))
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, key])
    rs = float(tc["rpm"]) / float(fc["rpm"])
    ls = math.log(rs)
    lt = math.log(max(float(tc["torque_nm"]), 1e-2) / max(float(fc["torque_nm"]), 1e-2))
    lf = math.log(max(float(tc["force_n"]), 1.0) / max(float(fc["force_n"]), 1.0))
    x = x.astype(np.float64)
    dc = x.mean()
    x = x - dc
    v, nn, h = _split(x)
    f = np.fft.rfftfreq(N + 2 * PAD, 1.0 / FS)
    # ---- modal gains of the vibration part (dB)
    nf = np.interp(f, F_KNOT, N_KNOT)
    db = 10.0 * nf * math.log10(rs) + 20.0 * rng.uniform(*P_FORCE) * lf / math.log(10.0)
    sd = math.sqrt((SIG_SPEED * ls) ** 2 + (SIG_TORQUE * lt) ** 2 + (SIG_FORCE * lf) ** 2)
    db = db + _smooth_curve(f, rng, sd)
    g = 10.0 ** (db / 20.0)
    if abs(ls) > 0.01:
        v = _respace(v, rs, rng)
    V = np.fft.rfft(np.pad(v, PAD, mode="reflect"))
    # ---- Hertz-stiffness shift of the low modes, joint stiffness of the housing modes (about 1 % at most)
    if abs(lf) > 0.01:
        u = math.exp(lf * rng.uniform(0.0, 1.0 / 6.0))
        hi = math.exp(lf * rng.normal(0.0, 0.008))
        k = np.interp(f, (0.0, WARP_HZ, 2.0 * WARP_HZ), (u, u, hi))
        src = f / np.maximum(k, 1e-3)
        A = np.interp(src, f, uniform_filter1d(np.abs(V), 9))
        g = g * (A / np.maximum(uniform_filter1d(np.abs(V), 9), 1e-12)).clip(0.25, 4.0)
    H = np.fft.rfft(np.pad(h, PAD, mode="reflect"))
    nn = nn + np.fft.irfft(H * np.sqrt(1.0 - np.minimum(g * g, 1.0)), N + 2 * PAD)[PAD:PAD + N]
    v = np.fft.irfft(V * g, N + 2 * PAD)[PAD:PAD + N]
    # ---- impacts and rolling background scale differently with the load (and the load zone narrows): crest change
    if abs(lf) > 0.01:
        e = _env(v, 128)
        q = rng.normal(0.0, Q_FORCE) * min(abs(lf), 1.5)
        m = (e / np.sqrt(np.mean(e * e) + 1e-18)).clip(0.3, 4.0) ** q
        s0 = v.std()
        v = v * uniform_filter1d(m, 64, mode="nearest")
        v *= s0 / (v.std() + 1e-12)
    return v + nn + dc


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    return np.stack([_one(x, from_cond, to_cond, seed) for x in X]).astype(np.float32)
