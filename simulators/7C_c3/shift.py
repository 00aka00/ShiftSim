"""Physics simulator of a working-condition change for PU bearing vibration windows (64 kHz, 3200 samples).

Signal model (per window):  x[n] = dc + m[n] + e[n]
  dc : sensor offset (condition independent, kept).
  e  : acquisition artefact: bursts that live on ONE sample parity at a time (every other sample), flat
       spectrum 0-32 kHz, level fixed per recording session and identical at every rpm/load (checked on
       load6/8/9).  Because e[n](-1)^n = +-e[n] inside a burst, its spectrum is mirror-symmetric about 16 kHz,
       so it is recovered from the >16 kHz band (where the mechanical signal is absent): kept as is.
  m  : mechanical vibration (< ~13 kHz): defect impacts ringing fixed structural resonances + rig components.
A condition change acts on m only:
  1. impact repetition rate ~ rpm * (1 - slip(F)): m is resampled in time (impact spacing and shaft lines
     follow the speed); above ~1 kHz the source's smoothed spectral envelope (resonances do NOT move with
     speed) is re-imposed, with impact power proportional to the impact rate.
  2. impact amplitude (> ~1.5 kHz) ~ rpm^A_SPEED (fitted load8->load9) * F^a_F (ball-load / Hertz contact
     physics, a_F randomised) ; rig band (< ~0.7 kHz) nearly condition independent.
  3. torque: load6 vs load8 differ < 0.3 dB in every band -> no direct amplitude effect.
Because e is unchanged, a weaker m (lower load or speed) automatically lowers the signal-to-artefact ratio and
raises the impulsiveness of the window, as seen in the real low-speed domain.
Uncertain exponents/offsets are drawn per window from (seed, window content): deterministic, window-local.
"""
import math
import zlib
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample

FS = 64000.0
F_MIRROR = 16000.0                 # Hz, fs/4: symmetry axis of the parity artefact
F_CLEAN = 12000.0                  # Hz, artefact-parity decision is made on the residual above this
F_LO, F_HI = 700.0, 1500.0         # Hz, transition rig band -> impact/resonance band
A_SPEED = 1.4                      # impact amplitude ~ rpm^1.4 (load8 -> load9, impact-rate effect removed)
A_SPEED_LO = 0.0
A_FORCE = (0.6, 1.2)               # impact amplitude ~ F^a, a ~ U(range)
A_FORCE_LO = (0.0, 0.4)
A_TORQUE = 0.0
SLIP0 = 0.01                       # rolling-element slip at 1000 N, grows as sqrt(1000 N / F)
GAIN_JITTER_DB = 1.5
SMOOTH_BINS = 15                   # spectral-envelope smoothing (15 x 20 Hz, wider than fault-line spacing)
H_MAX = 30.0
CHUNK = 300


def _slip(c):
    return SLIP0 * math.sqrt(1000.0 / max(float(c["force_n"]), 1.0))


def _band(Xf, freqs, lo, hi, N):
    return np.fft.irfft(Xf * ((freqs >= lo) & (freqs < hi))[None, :], n=N, axis=1)


def split_artefact(x):
    """x (n, N) zero-mean -> (m, e): e = single-parity burst artefact rebuilt from its >16 kHz image."""
    n, N = x.shape
    freqs = np.fft.rfftfreq(N, 1.0 / FS)
    Xf = np.fft.rfft(x, axis=1)
    h = _band(Xf, freqs, F_MIRROR, FS, N)
    par = (np.arange(N) % 2)[None, :]
    cand = [2.0 * h * (par == q) for q in (0, 1)]
    loc = [uniform_filter1d(_band(np.fft.rfft(x - c, axis=1), freqs, F_CLEAN, FS, N) ** 2, 15, axis=1)
           for c in cand]
    w = uniform_filter1d((loc[0] < loc[1]).astype(float), 5, axis=1)
    e = w * cand[0] + (1.0 - w) * cand[1]
    return x - e, e


def _rescale_time(x, alpha, off):
    """y(t) = x(alpha * t + off): band-limited (FFT) resampling of the circularly extended window."""
    n, N = x.shape
    reps = int(math.ceil(alpha + 2 * 64.0 / N)) + 1
    xe = np.tile(x, (1, reps))
    M = int(round(xe.shape[1] / alpha))
    ye = resample(xe, M, axis=1)
    rows = np.arange(n)[:, None]
    idx = np.clip(np.round(off / alpha).astype(np.int64), 0, M - N)[:, None] + np.arange(N)[None, :]
    return ye[rows, idx]


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    n, N = X.shape
    if n > CHUNK:                                        # bounded memory; rows are independent anyway
        return np.concatenate([transform(X[i:i + CHUNK], from_cond, to_cond, seed) for i in range(0, n, CHUNK)])
    fc, tc = from_cond, to_cond
    rs = tc["rpm"] / fc["rpm"]
    rf = max(float(tc["force_n"]), 1.0) / max(float(fc["force_n"]), 1.0)
    rt = max(float(tc["torque_nm"]), 1e-3) / max(float(fc["torque_nm"]), 1e-3)
    if abs(rs - 1) < 1e-6 and abs(rf - 1) < 1e-6 and abs(rt - 1) < 1e-6:
        return X.astype(np.float32)

    # per-window random numbers, depending only on (seed, window content)
    U = np.empty((n, 4))
    for i in range(n):
        rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(np.ascontiguousarray(X[i]).tobytes())])
        U[i] = rng.random(4)

    dc = X.mean(1, keepdims=True)
    m, e = split_artefact(X - dc)
    freqs = np.fft.rfftfreq(N, 1.0 / FS)
    Mf = np.fft.rfft(m, axis=1)
    t = np.clip((np.log(np.maximum(freqs, 1.0)) - math.log(F_LO)) / (math.log(F_HI) - math.log(F_LO)), 0.0, 1.0)
    t = (t * t * (3.0 - 2.0 * t))[None, :]               # 0: rig band, 1: impact/resonance band

    # 1. impact repetition rate (speed + slip)
    alpha = rs * (1.0 - _slip(tc)) / (1.0 - _slip(fc))
    tsm = abs(alpha - 1.0) > 1e-3
    if tsm:
        span = max(N * (1.0 - alpha), 0.0)
        off = 64.0 + U[:, 3] * max(span - 128.0, 0.0)
        Zf = np.fft.rfft(_rescale_time(m, alpha, off), axis=1)
    else:
        Zf = Mf

    # 2./3. amplitude law of the mechanical part
    a_f = A_FORCE[0] + (A_FORCE[1] - A_FORCE[0]) * U[:, 0:1]
    a_fl = A_FORCE_LO[0] + (A_FORCE_LO[1] - A_FORCE_LO[0]) * U[:, 1:2]
    lj = math.log(10.0) * GAIN_JITTER_DB * (2.0 * U[:, 2:3] - 1.0) / 20.0
    lg_hi = A_SPEED * math.log(rs) + a_f * math.log(rf) + A_TORQUE * math.log(rt) + lj
    lg_lo = A_SPEED_LO * math.log(rs) + a_fl * math.log(rf)
    lG = lg_lo + (lg_hi - lg_lo) * t                     # (n, nf) log amplitude gain on m
    if tsm:
        sm = lambda P: uniform_filter1d(P, SMOOTH_BINS, axis=1, mode="nearest")
        lh = 0.5 * np.log((alpha * sm(np.abs(Mf) ** 2) + 1e-30) / (sm(np.abs(Zf) ** 2) + 1e-30))
        lG = lG + t * np.minimum(lh, math.log(H_MAX))
    Yf = np.exp(lG) * Zf * (freqs < F_MIRROR)[None, :]
    y = np.fft.irfft(Yf, n=N, axis=1) + e + dc
    return y.astype(np.float32)
