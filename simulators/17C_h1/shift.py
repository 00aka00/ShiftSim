"""Physics simulator of a motor-speed change for HUST ER-16K bearing vibration windows.

Signal model:  x = x_shaft (low band: shaft harmonics, fault-rate lines; frequencies scale with speed)
                 + x_hi    (high band: structural resonances 1/A(z), FIXED in frequency, driven by an
                            impulsive source e = impacts at the fault rate (~speed, modulated at f_r /
                            cage rate) + a broadband background floor)
Speed ratio r = rpm_to / rpm_from.
 * low band  -> time-compressed by r (all frequencies x r), periodic continuation over the shaft
                period; harmonic order m gets log-gain B(m) per Hz of shaft speed (shaft forces and
                rig transmission: 1x and 2x grow steeply, higher orders little)
 * high band -> LPC source-filter split per window: residual e(t) -> sqrt(r) e(r t) (impact times
                t_i / r, modulation rates x r, per-impact energy kept) x r^A_IMP; residual floor
                (robust sigma) raised to r^A_BG with white noise; re-filtered by the SAME 1/A(z)
Gains get a small seeded random jitter (domain randomisation of the uncertain exponents).
"""
import zlib
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter, resample

FS = 25600.0
A_IMP, A_BG, J_IMP, J_BG = 0.4, 4.0, 0.3, 1.0   # high-band speed exponents and their +- jitter
M_K = [1.0, 2.0, 3.0, 4.0]                # shaft-harmonic orders ...
B_K = [0.085, 0.22, 0.03, 0.02]           # ... and their log-amplitude growth per Hz of shaft speed
J_ALL, J_ORD = 0.03, 0.03                 # +- jitter (per Hz): common and per-order
F_X0, F_X1 = 600.0, 900.0                 # low/high crossover (cosine taper)
F_S0, F_S1 = 30.0, 45.0                   # below: sub-synchronous drift (not shaft-locked), kept as is
B0, A_BABS, RPM0 = 0.12, 3.5, 3861.0      # absolute rig background (high-band rms) at RPM0 and its exponent
ORDER, LAG_BW, WNC, PRE = 32, 40.0, 1e-4, 256   # LPC order, lag-window bw (Hz), noise corr., pre-roll


def _band(x, f0=F_X0, f1=F_X1, kind="lp"):
    """Zero-phase FFT filter with mirror padding. kind: 'sub' complementary raised-cosine low-pass;
    'lp'/'hp' power-complementary pair (cos/sin taper: lp(lp x) + hp(hp x) = x)."""
    n, N = x.shape
    pad = N // 4
    xp = np.concatenate([x[:, pad:0:-1], x, x[:, -2:-pad - 2:-1]], axis=1)
    f = np.fft.rfftfreq(xp.shape[1], 1.0 / FS)
    t = np.clip((f - f0) / (f1 - f0), 0.0, 1.0)
    m = {"sub": 0.5 * (1.0 + np.cos(np.pi * t)), "lp": np.cos(0.5 * np.pi * t), "hp": np.sin(0.5 * np.pi * t)}[kind]
    return np.fft.irfft(np.fft.rfft(xp, axis=1) * m, xp.shape[1], axis=1)[:, pad:pad + N]


def _order_gain(x, fr, dfr, u):
    """Shaft-locked components at order m = f/fr get gain exp((B(m) + jitter) * dfr) (mirror-padded FFT)."""
    n, N = x.shape
    pad = N // 4
    xp = np.concatenate([x[:, pad:0:-1], x, x[:, -2:-pad - 2:-1]], axis=1)
    m = np.fft.rfftfreq(xp.shape[1], 1.0 / FS) / fr
    b = np.interp(m, M_K, B_K)[None, :] + J_ALL * u[:, :1]
    for k, mk in enumerate(M_K):
        b = b + J_ORD * u[:, 1 + k:2 + k] * np.clip(1.0 - np.abs(m - mk), 0.0, 1.0)[None, :]
    return np.fft.irfft(np.fft.rfft(xp, axis=1) * np.exp(b * dfr), xp.shape[1], axis=1)[:, pad:pad + N]


def _resample_periodic(x, r, period):
    """y[m] = x(m r); beyond the window end continue x periodically with the shaft period."""
    n, N = x.shape
    t = np.arange(N) * r
    over = t > N - 1
    t[over] = t[over] - np.ceil((t[over] - (N - 1)) / period) * period
    t = np.clip(t, 0, N - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, N - 1)
    w = t - i0
    return x[:, i0] * (1 - w) + x[:, i1] * w


def _lpc(x, order):
    """Autocorrelation-method LPC (Hann window, lag window, white-noise correction): stable 1/A."""
    xw = x * np.hanning(len(x))
    nf = 1 << int(np.ceil(np.log2(2 * len(x))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(xw, nf)) ** 2, nf)[:order + 1]
    ac = ac * np.exp(-0.5 * (2 * np.pi * LAG_BW / FS * np.arange(order + 1)) ** 2)
    ac[0] = ac[0] * (1.0 + WNC) + 1e-20
    a = solve_toeplitz(ac[:order], ac[1:order + 1])
    return np.concatenate([[1.0], -a])


def _source_filter_shift(xh, r, g_imp, g_bg, b_add, rng_noise):
    n, N = xh.shape
    out = np.empty_like(xh)
    L = N + PRE
    pr = int(np.ceil(PRE * r))
    M = pr + int(np.ceil(N * r)) + PRE // 4        # margin against FFT-resample wrap-around
    s0 = int(round(pr / r)) - PRE                  # output index where the pre-roll ends
    for i in range(n):
        A = _lpc(xh[i], ORDER)
        e = lfilter(A, [1.0], xh[i])
        ext = np.concatenate([e[pr:0:-1], e])          # mirrored pre-roll (warm filter state)
        while len(ext) < M:                            # mirrored continuation past the window end
            ext = np.concatenate([ext, ext[-2::-1]])
        eo = resample(ext[:M], int(round(M / r)))[s0:s0 + L] * np.sqrt(r)
        sig = 1.4826 * np.median(np.abs(e - np.median(e))) + 1e-12
        nz = rng_noise[i, :L]
        if r < 1.0:   # band above r*fs/2 got no excitation: refill with floor-level white noise
            z = np.fft.rfft(nz[::-1])
            z[:int(r * len(z))] = 0.0
            eo = eo + np.fft.irfft(z, L) * sig
        add = g_bg[i] ** 2 - g_imp[i] ** 2
        if add > 0:   # floor grows relatively, but at most by the absolute rig-background increase
            cap = b_add * np.std(e) / (np.std(xh[i]) + 1e-12)
            eo = eo * g_imp[i] + nz * min(sig * np.sqrt(add), cap)
        else:         # slowing down: shrink the floor (small residual values), keep the impacts
            keep = max(g_bg[i] / g_imp[i], 0.05)
            eo = eo * g_imp[i] * (keep + (1.0 - keep) * (1.0 - np.exp(-(eo / (3.0 * sig)) ** 2)))
        out[i] = lfilter([1.0], A, eo)[PRE:]
    return out


def _rpm(c):
    return float(c["rpm"]) if c.get("rpm") is not None else 59.4 * float(c["set_hz"])


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    n, N = X.shape
    rpm0 = _rpm(from_cond)
    rpm1 = _rpm(to_cond)
    r = rpm1 / rpm0
    lr = np.log(r)
    # per-window deterministic randomness (depends only on window bytes, conditions and seed)
    jit = np.empty((n, 3 + 1 + len(M_K)))
    noise = np.empty((n, N + PRE))
    for i in range(n):
        h = zlib.crc32(np.ascontiguousarray(X[i], dtype=np.float32).tobytes())
        g = np.random.default_rng([int(seed) & 0xFFFFFFFF, h, int(round(rpm0)), int(round(rpm1))])
        jit[i] = g.uniform(-1.0, 1.0, 3 + 1 + len(M_K))
        noise[i] = g.standard_normal(N + PRE)
    mu = X.mean(1, keepdims=True)
    x = X - mu
    xs = _band(x, F_S0, F_S1, "sub")
    xl = _band(x - xs, kind="lp")
    xh = _band(x - xs, kind="hp")
    # low band: shaft-locked components, frequencies scale with speed
    yl = _resample_periodic(xl, r, FS * 60.0 / rpm0)
    yl = _order_gain(_band(yl, kind="lp"), rpm1 / 60.0, (rpm1 - rpm0) / 60.0, jit[:, 3:])
    # high band: resonances fixed, impact repetition / modulation rates scale with speed
    if abs(r - 1.0) < 1e-9:
        return X.astype(np.float32)
    g_imp = np.exp(lr * (A_IMP + J_IMP * jit[:, 1]))
    g_bg = np.exp(lr * (A_BG + J_BG * jit[:, 2]))
    b_add = B0 * np.sqrt(max((rpm1 / RPM0) ** (2 * A_BABS) - (rpm0 / RPM0) ** (2 * A_BABS), 0.0))
    yh = _source_filter_shift(xh, r, g_imp, g_bg, b_add, noise)
    yh = _band(yh, kind="hp")
    return (xs + yl + yh + mu).astype(np.float32)
