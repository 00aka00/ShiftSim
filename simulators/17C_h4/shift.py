"""Working-condition (shaft speed) simulator for HUST bearing vibration windows.

Source-filter model of one accelerometer window (see NOTES.md):
  x = rotor part (shaft harmonics, < ~1 kHz)  +  h * e
      h : speed-INDEPENDENT transmission path (structural resonances) -> all-pole LPC model of the window
      e : excitation (fault impacts + roughness/noise), whose timing is locked to the shaft
  A speed change by r = f_to / f_from
  * time-scales the rotor part and the excitation by r (shaft harmonics, impact repetition rates, AM at f_r and
    at the cage rate all move with speed; slip is assumed proportional);
  * keeps the resonances: the time-scaled excitation is re-filtered with the window's own LPC filter;
  * changes levels: shaft harmonics grow much faster with speed than the resonance band; within the
    excitation the stationary (roughness/noise) part grows faster than the discrete fault impacts
    (embedded level-vs-speed curves fitted on the 65/70/75 Hz source domains, clamped outside 35-95 Hz).
"""
import math
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

FS = 25600.0
ORDER = 96             # LPC order (resonance model)
WNC = 1e-4             # white-noise correction of the LPC autocorrelation
WARM = 400             # warm-up samples for the all-pole re-filtering
N_CROSS = 64           # crossfade length at the wrap seam (only needed when more signal is required)
F_X = 1000.0           # rotor / resonance crossover [Hz]
F_SH = 300.0           # below this the rotor band is shaft harmonics (full rotor gain)
F_DRIFT = 30.0         # below this: sensor drift, level not speed locked
SMOOTH_HZ = 300.0      # smoothing (sigma) of the excitation's broad spectral tilt
IMP_K = 3.0            # excitation envelope / median above which a sample counts as impulsive
# log-level curves vs. motor set frequency s: log A(s) = a1*(s-65) + a2*(s-65)^2  (fitted on sources)
LO_A1, LO_A2 = 0.160, -0.0030     # shaft harmonics (< F_SH)
BG_A1, BG_A2 = 0.077, -0.0030     # stationary excitation
IM_A1, IM_A2 = 0.010, -0.0030     # impulsive excitation (fault impacts)
S_MIN, S_MAX = 35.0, 95.0
# per-window randomisation of what the source data cannot pin down (std per 5 Hz-sized speed step)
JIT = 1.0              # global switch / scale
J_LO, J_SHAPE, J_BG, J_IM, J_R = 0.25, 0.2, 0.1, 0.15, 0.004


def _logamp(s, a1, a2):
    d = min(max(s, S_MIN), S_MAX) - 65.0
    return a1 * d + a2 * d * d


def _speed(c):
    if c.get("rpm"):
        return float(c["rpm"]) / 59.4
    return float(c["set_hz"])


def _rng_for(row, seed):
    b = np.ascontiguousarray(row[[0, 1, 7, 333, 1601, 2999]], dtype=np.float32).view(np.uint32)
    return np.random.default_rng([int(seed) & 0xFFFFFFFF] + [int(v) for v in b])


def _cubic(ext, pos):
    """Catmull-Rom interpolation of 1-D ext at fractional positions pos."""
    i = np.floor(pos).astype(np.int64)
    t = pos - i
    n = len(ext)
    p0, p1, p2, p3 = (ext[np.clip(i + k, 0, n - 1)] for k in (-1, 0, 1, 2))
    return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))


def _positions(n, r, rng):
    """Read positions (into the signal or its seamed periodic extension) for output samples -WARM..n-1."""
    m = n + WARM
    span = r * (m - 1)
    if span + 4 <= n:
        return rng.uniform(1.0, n - 2 - span), False
    return rng.uniform(0.0, n - N_CROSS) + n - N_CROSS + 1.0, True


def _extend(x, copies):
    n = len(x)
    w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(N_CROSS) + 0.5) / N_CROSS)
    seg = np.concatenate([x[:n - N_CROSS], x[n - N_CROSS:] * (1 - w) + x[:N_CROSS] * w])
    return np.concatenate([seg] * copies)


def _lpc(x):
    n = len(x)
    xw = x * np.hanning(n)
    S = np.abs(np.fft.rfft(xw, 2 * n)) ** 2
    ac = np.fft.irfft(S)[:ORDER + 1]
    ac[0] *= 1.0 + WNC
    if ac[0] <= 0:
        return np.r_[1.0, np.zeros(ORDER)]
    a = solve_toeplitz(ac[:ORDER], -ac[1:ORDER + 1])
    return np.r_[1.0, a]


def lpc_split(xh):
    """LPC filter a and circular excitation e of the resonance band."""
    a = _lpc(xh)
    e = lfilter(a, [1.0], np.r_[xh[-ORDER:], xh])[ORDER:]
    return a, e


def _smooth_env(z, m):
    S = np.abs(np.fft.rfft(z)) ** 2 / len(z)
    fz = np.fft.rfftfreq(len(z), 1.0 / FS)
    S = gaussian_filter1d(S, SMOOTH_HZ / (FS / len(z)), mode="nearest")
    return np.sqrt(np.interp(np.fft.rfftfreq(m, 1.0 / FS), fz, S) + 1e-30)


def _retilt(es, e):
    """Give the time-scaled excitation the broad spectral tilt of the original excitation
    (undoes interpolation losses and band-edge effects; the excitation carries no narrow resonances)."""
    m = len(es)
    eq = np.minimum(_smooth_env(e, m) / _smooth_env(es, m), 10.0)
    return np.fft.irfft(np.fft.rfft(es) * eq, m)


def impulsive_mask(e):
    env = gaussian_filter1d(np.abs(e), 6.0, mode="wrap")
    floor = np.median(env) + 1e-12
    return np.clip((env / floor - IMP_K) / IMP_K, 0.0, 1.0)


def bands(n):
    f = np.fft.rfftfreq(n, 1.0 / FS)
    lf = np.log(np.maximum(f, 1.0))
    w_hi = 0.5 + 0.5 * np.tanh((lf - math.log(F_X)) * 4.0)
    w_dr = 0.5 - 0.5 * np.tanh((lf - math.log(F_DRIFT)) * 4.0)
    sh = np.clip((math.log(F_X) - lf) / math.log(F_X / F_SH), 0.0, 1.0)
    return f, w_hi, w_dr, sh


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    n, L = X.shape
    s0, s1 = _speed(from_cond), _speed(to_cond)
    r = s1 / s0
    la = lambda a1, a2: _logamp(s1, a1, a2) - _logamp(s0, a1, a2)
    l_lo, l_bg, l_im = la(LO_A1, LO_A2), la(BG_A1, BG_A2), la(IM_A1, IM_A2)
    g_im, g_bg = math.exp(l_im), math.exp(l_bg)
    f, w_hi, w_dr, sh = bands(L)
    # rotor-band gain (output frequency): drift -> g_bg, shaft harmonics -> g_lo, tapering to g_bg at F_X
    g_rot = w_dr * g_bg + (1.0 - w_dr) * np.exp(l_bg + (l_lo - l_bg) * sh)
    out = np.empty((n, L), dtype=np.float32)
    for k in range(n):
        x = X[k]
        rng = _rng_for(X[k].astype(np.float32), seed)
        mu = x.mean()
        Xs = np.fft.rfft(x - mu)
        xl = np.fft.irfft(Xs * (1.0 - w_hi), L)
        xh = np.fft.irfft(Xs * w_hi, L)
        a, e = lpc_split(xh)
        # level / transmission uncertainty grows with the size of the speed change
        u = JIT * min(abs(math.log(r)) / 0.07, 2.0)
        rk = r * math.exp(JIT * J_R * rng.standard_normal())
        ph = rng.uniform(0.0, 2 * np.pi, 3)
        amp = J_SHAPE * u * rng.standard_normal(3)
        curve = sum(amp[j] * np.cos((j + 1) * np.pi * sh + ph[j]) for j in range(3))
        d_lo, d_bg, d_im = u * np.array([J_LO, J_BG, J_IM]) * rng.standard_normal(3)
        gk_rot = g_rot * np.exp((d_bg + (d_lo - d_bg) * sh + curve * (sh > 0)) * (1.0 - w_dr))
        gk_bg, gk_im = g_bg * math.exp(d_bg), g_im * math.exp(d_bg + d_im)
        tau, seamed = _positions(L, rk, rng)
        pos = tau + rk * np.arange(L + WARM)
        if seamed:
            cp = 3 + int(rk * (L + WARM) // L)
            xl_e, e_e = _extend(xl, cp), _extend(e, cp)
        else:
            xl_e, e_e = xl, e
        yl = _cubic(xl_e, pos)[WARM:]
        es = _cubic(e_e, pos)
        es = _retilt(es, e)
        m = impulsive_mask(es)
        es = es * (gk_im * m + gk_bg * (1.0 - m))
        yh = lfilter([1.0], a, es)[WARM:]
        yh = np.fft.irfft(np.fft.rfft(yh) * w_hi, L)
        yl = np.fft.irfft(np.fft.rfft(yl) * (1.0 - w_hi) * gk_rot, L)
        y = yl + yh + mu
        if not np.all(np.isfinite(y)):
            y = (x - mu) * g_bg + mu
        out[k] = y.astype(np.float32)
    return out
