"""Physics simulator of a motor-speed change for HUST bearing vibration windows.

Model:  x(t) = speed-locked low-frequency part (shaft harmonics, fault-rate lines)
             + impacts / broadband noise filtered by fixed structural resonances.
Speed ratio r = rpm_to / rpm_from (constant slip).
 1. Kinematics: time axis compressed by r (impact repetition, AM at f_r, cage rate,
    shaft harmonics all scale with speed).  Done by FFT resampling of the window,
    extended at both ends by copies shifted by whole shaft periods (keeps the
    shaft-locked waveform continuous).
 2. Transmission path: resonances do NOT move.  Above ~1 kHz the resampled spectrum is
    re-shaped so that its smoothed spectral envelope equals the source window's own
    envelope (resonance positions/widths restored, line spacing = new fault rate).
 3. Amplitudes: >1 kHz level compressed in dB toward a common speed-driven level (weak
    signatures grow fast with speed, strong impact signals slowly); within that band the
    envelope peaks (impacts) grow r^-Q_IMP slower than the stationary background (soft
    envelope mask), so impacts get buried at higher speed as in the data.  Low band:
    speed^P_LF plus extra gain at shaft orders 2 and 3 (rig resonance ~150-220 Hz),
    tabulated vs set frequency at 65/70/75 Hz and extrapolated at half slope.
 4. Small seeded per-window gain jitter (uncertainty of the extrapolated gains).
"""
import math
import numpy as np
from scipy.signal import resample, hilbert
from scipy.ndimage import uniform_filter1d

FS = 25600.0
# >1 kHz level: log-level compression toward a common speed-driven level L_FIX (dB re 1 unit^2):
# dL = C_HF * ln(r)/ln(75/65) * (L_FIX - L_in)   (weak signatures grow fast, strong impacts slowly)
C_HF, L_FIX, LR_REF = 0.395, -4.1, math.log(75.0 / 65.0)
Q_IMP = 3.0         # impacts (envelope peaks) grow r^-Q_IMP slower than the stationary background
FLOOR_K = 2.0       # envelope above FLOOR_K x median envelope counts as impact
ENV_LEN = 13        # envelope smoothing (samples, ~0.5 ms)
P_LF = 6.0          # amplitude exponent of the shaft-harmonic band vs speed
F_LO, F_HI = 500.0, 1000.0   # crossover speed-locked band -> fixed-resonance band (Hz)
SMOOTH_HZ = 300.0   # spectral-envelope smoothing (wider than fault line spacing)
GCLIP = 12.0        # max envelope correction (dB)
MARGIN = 128        # output samples of margin at each end (cropped)
# extra dB at shaft orders 2 and 3 on top of speed^P_LF, at set_hz = 65, 70, 75
KNOTS = np.array([65.0, 70.0, 75.0])
EXTRA = {2: np.array([0.0, 7.7, 15.0]), 3: np.array([0.0, 9.7, 8.5])}
JIT_LF, JIT_HF = 3.0, 1.0    # +- dB uniform jitter


def _table(vals, s):
    """piecewise linear in set_hz, extrapolated with half the end slope, clipped."""
    if s < KNOTS[0]:
        v = vals[0] + 0.5 * (vals[1] - vals[0]) / (KNOTS[1] - KNOTS[0]) * (s - KNOTS[0])
    elif s > KNOTS[-1]:
        v = vals[-1] + 0.5 * (vals[-1] - vals[-2]) / (KNOTS[-1] - KNOTS[-2]) * (s - KNOTS[-1])
    else:
        v = np.interp(s, KNOTS, vals)
    return float(np.clip(v, -20.0, 20.0))


def _smooth(P, df):
    """Gaussian smoothing of power spectra along the last axis (sigma in Hz)."""
    sig = SMOOTH_HZ / df
    h = int(math.ceil(3 * sig))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sig) ** 2)
    k /= k.sum()
    Pp = np.concatenate([P[:, h:0:-1], P, P[:, -2:-h - 2:-1]], axis=1)  # reflect
    from scipy.ndimage import convolve1d
    return convolve1d(Pp, k, axis=1, mode="nearest")[:, h:h + P.shape[1]]


def _extend(x, left, right, T):
    """extend rows of x by `left`/`right` samples using copies shifted by whole shaft
    periods (period P ~ k*T), with a short crossfade at the junctions."""
    n, N = x.shape
    P = int(round(T * max(1, math.floor(0.75 * N / T))))
    P = min(max(P, 1), N)
    t = np.arange(-left, N + right)
    idx = t.copy()
    hi = t >= N
    idx[hi] = t[hi] - P * np.ceil((t[hi] - N + 1) / P).astype(int)
    lo = t < 0
    idx[lo] = t[lo] + P * np.ceil(-t[lo] / P).astype(int)
    z = x[:, idx]
    K = min(32, N // 8)
    a = 0.5 - 0.5 * np.cos(np.pi * (np.arange(K) + 0.5) / K)
    if right > 0:   # fade last K real samples into the shifted copy
        j = left + N - K + np.arange(K)
        z[:, j] = (1 - a) * x[:, N - K:] + a * x[:, N - K - P + np.arange(K)] if N - K - P >= 0 else z[:, j]
    if left > 0:
        j = left + np.arange(K)
        src = P + np.arange(K)
        if src[-1] < N:
            z[:, j] = a * x[:, :K] + (1 - a) * x[:, src]
    return z


def _row_seeds(X, seed):
    q = np.round(X.astype(np.float64) * 1e4).astype(np.int64) % 1000003
    w = (np.arange(X.shape[1], dtype=np.int64) * 7919 + 1) % 1000003
    h = (q * w % 2147483647).sum(axis=1) % 2147483647
    return [(int(seed) * 1000003 + int(v)) % (2 ** 32) for v in h]


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    n, N = X.shape
    s0, s1 = float(from_cond["set_hz"]), float(to_cond["set_hz"])
    rpm0 = float(from_cond.get("rpm", 59.4 * s0)); rpm1 = float(to_cond.get("rpm", 59.4 * s1))
    r = rpm1 / rpm0
    fr0, fr1 = rpm0 / 60.0, rpm1 / 60.0
    mu = X.mean(axis=1, keepdims=True)
    x = X - mu

    # ---- 1. kinematic time compression (resampling) with margins
    Nout = N + 2 * MARGIN
    left = int(math.ceil(r * MARGIN))
    Lz = int(round(r * Nout))
    right = Lz - left - N
    z = _extend(x, left, max(right, 0), FS / fr0)
    if right < 0:
        z = z[:, :Lz]
    y = resample(z, Nout, axis=1)
    r_eff = Lz / Nout

    # ---- spectra
    Y = np.fft.rfft(y, axis=1)
    f = np.fft.rfftfreq(Nout, 1 / FS)
    df = f[1]
    Sy = _smooth(np.abs(Y) ** 2 / Nout, df)
    Xs = np.fft.rfft(x, axis=1)
    fx = np.fft.rfftfreq(N, 1 / FS)
    Sx0 = _smooth(np.abs(Xs) ** 2 / N, fx[1])
    Sx = np.stack([np.interp(f, fx, row) for row in Sx0])
    eps = 1e-12 * (Sx.mean(axis=1, keepdims=True) + 1e-30)

    # ---- 2. fixed-resonance envelope correction (dB), power preserving
    Genv = np.clip(10 * np.log10((Sx + eps) / (Sy + eps)), -GCLIP, GCLIP)
    nyq_src = FS / 2 * r_eff          # output frequencies above this have no source content
    empty = f > 0.97 * nyq_src
    Genv[:, empty] = 0.0

    # ---- 3. speed gains
    lf_db = 20 * P_LF * math.log10(r)
    order = f / fr1
    lf_curve = np.full_like(f, lf_db)
    for o, vals in EXTRA.items():
        bump = np.clip(1 - np.abs(order - o) / 0.5, 0, 1)
        lf_curve += bump * (_table(vals, s1) - _table(vals, s0))
    w = np.clip((F_HI - f) / (F_HI - F_LO), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)          # 1 in LF band, 0 in HF band

    seeds = _row_seeds(X, seed)
    taper = np.clip((f - 0.94 * nyq_src) / (0.03 * nyq_src + 1e-9), 0, 1)
    jit = np.array([np.random.default_rng(sd).uniform(-1, 1, 2) for sd in seeds])
    Ylf = Y * w * 10 ** ((lf_curve[None] + JIT_LF * jit[:, :1]) / 20)
    Yhf = Y * (1 - w) * 10 ** (Genv / 20)
    if r_eff < 1:   # slower target: fill band above stretched Nyquist with envelope-shaped noise
        ph = np.stack([np.exp(2j * np.pi * np.random.default_rng(sd + 1).random(f.size)) for sd in seeds])
        Yhf = (1 - taper) * Yhf + taper * np.sqrt(Sx * Nout) * ph
    ylf = np.fft.irfft(Ylf, n=Nout, axis=1)
    yhf = np.fft.irfft(Yhf, n=Nout, axis=1)
    # ---- impacts vs stationary background: soft envelope mask, different speed laws
    env = np.abs(hilbert(yhf, axis=1))
    env = uniform_filter1d(env, ENV_LEN, axis=1)
    floor = FLOOR_K * np.median(env, axis=1, keepdims=True)
    msk = np.minimum(1.0, floor / (env + 1e-12))
    fx_hi = fx >= F_HI
    L_in = 10 * np.log10(2 * (np.abs(Xs[:, fx_hi]) ** 2).sum(axis=1, keepdims=True) / N ** 2 + 1e-20)
    comp = float(np.clip(C_HF * math.log(r) / LR_REF, -0.6, 0.6))
    dL = comp * (L_FIX - L_in) + JIT_HF * jit[:, 1:]
    g_b = 10 ** (dL / 20)
    g_i = g_b * r ** (-Q_IMP)
    yhf = yhf * (msk * g_b + (1 - msk) * g_i)
    y = ylf + yhf
    return (y[:, MARGIN:MARGIN + N] + mu).astype(np.float32)
