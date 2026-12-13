"""Physics simulator of a working-condition change for PU bearing vibration windows (64 kHz, 3200 samples).

Speed change (alpha = rpm_to / rpm_from):
  * signal split at ~1.2 kHz into a speed-locked low band (shaft / fault-order harmonics, electrical
    frequency) and a resonance band (impacts ringing structural modes that do NOT move with speed);
  * low band: time-resampled by 1/alpha (all its frequencies scale with speed), amplitude ~ alpha^q;
  * resonance band: the window is cut at envelope minima into impact segments; each segment keeps its
    waveform (resonance frequencies/damping fixed) but is re-placed at t/alpha, so impact repetition rate,
    IR amplitude modulation (f_r) and shaft angle all scale with speed; the stretched gaps are filled with
    stationary background noise synthesised from the quiet part of the same window;
  * impact amplitude ~ alpha^p (impact velocity), background floor ~ alpha^r with r < p (SNR drops at low
    speed), longer contact pulses at low speed excite high resonances less (spectral tilt alpha^tau).
Load change: fixed-frequency transmission gain curves vs ln(force) and ln(torque), fitted as mean per-band
log-power ratios between source domains (load7 vs load8: force, load6 vs load8: torque).
Uncertain exponents are randomised per window (deterministic given seed and window content).
"""
import math
import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

FS = 64000.0
N_OUT = 3200
F_CROSS = 1200.0
# band centres (Hz) and fitted d ln(power) / d ln(force), d ln(power) / d ln(torque)
_FC = np.array([250, 750, 1500, 2500, 3500, 4500, 5750, 7250, 9000, 11500, 14500, 19000, 27000], float)
_BF = np.array([-0.06, 0.08, 0.65, -0.30, 0.34, 0.20, 0.41, 0.51, -0.07, -0.27, 0.06, -0.02, -0.02]) / math.log(2.5)
_BT = np.array([-0.12, -0.16, 0.0, 0.03, 0.01, -0.01, -0.03, 0.06, -0.01, -0.05, 0.0, 0.0, -0.01]) / math.log(7.0)
_SOS = signal.butter(4, F_CROSS / (FS / 2), "low", output="sos")


def _row_seed(x):
    u = np.frombuffer(np.ascontiguousarray(x, dtype=np.float32).tobytes(), dtype=np.uint32).astype(np.uint64)
    w = np.arange(1, len(u) + 1, dtype=np.uint64)
    return int(np.bitwise_xor.reduce(u * w) % np.uint64(2 ** 31)), int(u.sum() % np.uint64(2 ** 31))


def _extend(x, n_need):
    """Tile the window (with a short crossfade) when a speed-up needs more input than one window."""
    if len(x) >= n_need:
        return x
    k = 64
    ramp = np.linspace(0.0, 1.0, k)
    out = x.copy()
    while len(out) < n_need:
        nxt = x.copy()
        nxt[:k] = out[-k:] * (1 - ramp) + nxt[:k] * ramp
        out = np.concatenate([out[:-k], nxt])
    return out


def _background(xh, env, lo, hi, n, rng):
    """Stationary noise with the spectrum/level of the quiet part of the resonance band."""
    seg, e = xh[lo:hi], env[lo:hi]
    q = seg[e <= np.quantile(e, 0.4)]
    if len(q) < 64:
        q = seg
    f, p = signal.welch(q, FS, nperseg=min(256, len(q)))
    w = np.fft.rfft(rng.standard_normal(n))
    mag = np.sqrt(np.interp(np.fft.rfftfreq(n, 1 / FS), f, p))
    b = np.fft.irfft(w * mag, n)
    return b * (q.std() / max(b.std(), 1e-12)), q.std()


def _speed(x, alpha, rng):
    n = N_OUT
    span = n * alpha
    ext = _extend(x, int(math.ceil(span)) + 8)
    u = rng.uniform(0, max(len(ext) - span - 2, 0))
    xl = signal.sosfiltfilt(_SOS, ext)
    xh = ext - xl
    # --- speed-locked low band: resample in time
    t_in = u + np.arange(n) * alpha
    q_low = rng.uniform(1.0, 2.0)
    yl = np.interp(t_in, np.arange(len(ext)), xl) * alpha ** q_low
    if alpha < 1:  # band [alpha*F_CROSS, F_CROSS] emptied by the resampling: refill with source-level noise
        f, p = signal.welch(ext, FS, nperseg=512)
        fo = np.fft.rfftfreq(n, 1 / FS)
        m = np.clip((fo - alpha * F_CROSS) / 100.0, 0, 1) * np.clip((F_CROSS + 100.0 - fo) / 100.0, 0, 1)
        sp = np.fft.rfft(rng.standard_normal(n)) * np.sqrt(np.interp(fo, f, p) * FS / 2) * m
        yl += np.fft.irfft(sp, n) * alpha ** q_low
    # --- resonance band: re-space impact segments
    env = uniform_filter1d(np.abs(signal.hilbert(xh)), 48)
    lo, hi = int(u), min(int(math.ceil(u + span)) + 1, len(ext))
    yb, sig_q = _background(xh, env, lo, hi, n, rng)
    mins = env == minimum_filter1d(env, 129)
    cuts = np.flatnonzero(mins[lo:hi]) + lo
    cuts = np.unique(np.concatenate([[lo], cuts, [hi]]))
    yh = yb.copy()
    k = 16
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        p = max(int(round((s0 - u) / alpha)), 0)
        L = min(s1 - s0 + k, len(ext) - s0, n - p)
        if L <= 2 * k or p >= n:
            continue
        seg = xh[s0:s0 + L]
        w = np.ones(L)
        w[:k] = np.linspace(0, 1, k)
        w[-k:] = np.linspace(1, 0, k)
        yh[p:p + L] = yh[p:p + L] * (1 - w) + seg * w
    # amplitudes: impacts ~ alpha^p, noise floor ~ alpha^r, contact-pulse spectral tilt
    pe, tau = rng.uniform(0.7, 1.3), rng.uniform(0.0, 0.5)
    re_ = pe - rng.uniform(0.0, 0.5)
    Y = np.fft.rfft(yh * alpha ** pe)
    f = np.fft.rfftfreq(n, 1 / FS)
    Y *= alpha ** (tau * np.clip(np.log2(np.maximum(f, 1.0) / 3000.0), 0.0, 3.0))
    yh = np.fft.irfft(Y, n)
    extra = alpha ** (2 * re_) - alpha ** (2 * pe)
    if extra > 0:
        yh += _background(xh, env, lo, hi, n, rng)[0] * math.sqrt(extra)
    return yl + yh


def _load(y, fc, tc, rng):
    lf = math.log(max(tc["force_n"], 1.0) / max(fc["force_n"], 1.0))
    lt = math.log(max(tc["torque_nm"], 0.05) / max(fc["torque_nm"], 0.05))
    if abs(lf) < 1e-9 and abs(lt) < 1e-9:
        return y
    g = rng.uniform(0.7, 1.3)
    f = np.fft.rfftfreq(len(y), 1 / FS)
    lfc = np.log(np.maximum(f, _FC[0]))
    lnp = np.interp(lfc, np.log(_FC), _BF) * lf + np.interp(lfc, np.log(_FC), _BT) * lt
    return np.fft.irfft(np.fft.rfft(y) * np.exp(0.5 * g * lnp), len(y))


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    out = np.empty((len(X), N_OUT), dtype=np.float32)
    ratio = float(to_cond["rpm"]) / float(from_cond["rpm"])
    for i in range(len(X)):
        x = X[i].astype(np.float64)
        rng = np.random.default_rng([int(seed) % (2 ** 31), *_row_seed(X[i])])
        mu = x.mean()
        y = x - mu
        if abs(ratio - 1.0) > 1e-3:
            y = _speed(y, ratio * (1.0 + rng.normal(0.0, 0.01)), rng)
        y = _load(y, from_cond, to_cond, rng)
        out[i] = (y + mu).astype(np.float32)
    return out
