"""Physics simulator of a motor-speed change for HUSTbearing vibration windows (fs = 25.6 kHz, 3200 samples).

The window is split (zero-phase FFT masks) into three parts that react differently to a speed change
(r = rpm_to / rpm_from):
  VLF  (< ~30 Hz)   : drift / foundation motion, not locked to the shaft -> kept in time, power ~ r^3
  LF   (~30-800 Hz) : shaft-locked harmonics (imbalance, misalignment, 2x, cage/ball/race tones)
                      -> every frequency scales with speed: cubic-spline time-axis resampling by r,
                         power ~ r^14 (rotor forces ~ w^2 times a rig response rising with frequency)
  HF   (> ~800 Hz)  : bearing impacts ringing fixed structural resonances -> impact repetition rate and
                      the f_r / cage modulation scale with speed but the carrier frequencies do NOT:
                      pitch-preserving time-scale modification (WSOLA, 1.25 ms grains) by 1/r,
                      power ~ r^5.5 (impact energy grows with speed).
Then the smoothed spectral envelope of the sum is reset to the input's envelope (frequency-scaled for LF,
unchanged for VLF/HF, the transmission path does not move) times the gains: this removes WSOLA splice noise,
fills the crossover and keeps the DAQ anti-alias roll-off.  Per window (seeded by its content + seed):
random analysis start, +-1 % speed jitter (slip), 25 % jitter of the exponents.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline

FS = 25600.0
# power exponents d ln P / d ln(speed), fitted on the three source domains (class-median band slopes,
# then tuned so per-class waveform statistics of 75->70, 80->70, 80->75 ... match the real domain)
_E_HF = 5.5       # impact / resonance band
_E_LF = 14.0      # shaft-locked band
_E_VLF = 3.0      # drift band
_EJ = 0.25        # relative jitter of the exponents (extrapolation uncertainty)
_SJ = 0.01        # relative jitter of the speed ratio (slip / speed-controller uncertainty)
_F_VLF = 30.0     # VLF / LF crossover (Hz)
_F_C = 800.0      # LF / HF crossover centre (Hz)
_W_C = 400.0      # crossover width (Hz)
_GRAIN = 32       # WSOLA grain length (samples, 1.25 ms: shorter than any impact period)
_SMW = 61         # spectral-envelope smoothing width (bins of 8 Hz, ~0.5 kHz)
_TOL = 8          # WSOLA alignment tolerance (samples, ~ one carrier period)


def _win_rng(x, seed):
    """Per-window deterministic RNG: depends only on the window content and the seed."""
    v = np.asarray(x, dtype=np.float64)
    h = float(np.dot(v[::7], np.cos(np.arange(v[::7].size) * 0.37)))
    k = int(abs(h) * 1e6) % 2147483647
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, k])


def _masks(n):
    f = np.fft.rfftfreq(n, 1.0 / FS)
    lo = 0.5 * (1 + np.cos(np.pi * np.clip((f - _F_C + _W_C / 2) / _W_C, 0, 1)))      # 1 below crossover
    vl = 0.5 * (1 + np.cos(np.pi * np.clip((f - _F_VLF / 2) / _F_VLF, 0, 1)))          # 1 below ~15 Hz
    return f, vl, lo * (1 - vl), 1 - lo


def _pad_sym(x, left, right):
    """Symmetric extension along axis 1 (repeated as needed)."""
    while left > 0 or right > 0:
        l = min(left, x.shape[1] - 1)
        r = min(right, x.shape[1] - 1)
        x = np.concatenate([x[:, 1:l + 1][:, ::-1], x, x[:, -r - 1:-1][:, ::-1]], axis=1)
        left -= l
        right -= r
    return x


def _wsola(xp, start, r, n_out):
    """Pitch-preserving time stretch by 1/r. xp: padded input (n, L); start: (n,) analysis start index."""
    n = xp.shape[0]
    N, Hs, T = _GRAIN, _GRAIN // 2, _TOL
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)       # periodic Hann: sums to 1 at 50 % overlap
    M = int(math.ceil(n_out / Hs)) + 1
    y = np.zeros((n, M * Hs + N))
    rows = np.arange(n)[:, None, None]
    dl = np.arange(-T, T + 1)[None, :, None]
    jj = np.arange(N)[None, None, :]
    prev = None
    for m in range(M):
        a = np.round(start + (m - 1) * Hs * r).astype(np.int64)
        if prev is None:
            p = a
        else:
            tgt = xp[np.arange(n)[:, None], (prev + Hs)[:, None] + np.arange(N)[None, :]]
            cand = xp[rows, a[:, None, None] + dl + jj]                       # (n, 2T+1, N)
            num = np.einsum('nkj,nj->nk', cand, tgt)
            den = np.sqrt((cand ** 2).sum(-1) + 1e-12)
            p = a + np.argmax(num / den, axis=1) - T
        y[:, m * Hs:m * Hs + N] += w[None, :] * xp[np.arange(n)[:, None], p[:, None] + np.arange(N)[None, :]]
        prev = p
    return y[:, Hs:Hs + n_out]     # drop the first half-grain (only one window there)


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    n, L = X.shape
    r0 = float(to_cond['rpm']) / float(from_cond['rpm'])       # frequency ratio target / source
    if abs(r0 - 1) < 1e-9:
        return X.astype(np.float32)
    rngs = [_win_rng(X[i], seed) for i in range(n)]
    jit = np.array([g.normal(0, 1, 4) for g in rngs])            # exponent / slip uncertainty (augmentation)
    u = np.array([g.random() for g in rngs])
    r = r0 * np.exp(_SJ * np.clip(jit[:, 3], -2, 2))             # per-window speed ratio (slip jitter)
    lr = np.log(r)[:, None]
    jt = 1 + _EJ * np.clip(jit[:, :3], -2, 2)

    mu = X.mean(1, keepdims=True)
    Z = X - mu
    f, m_vlf, m_lf, m_hf = _masks(L)
    S = np.fft.rfft(Z, axis=1)
    x_vlf = np.fft.irfft(S * m_vlf, L, axis=1)
    x_lf = np.fft.irfft(S * m_lf, L, axis=1)
    x_hf = np.fft.irfft(S * m_hf, L, axis=1)

    need = L * r                                                  # input span consumed by the output
    slack = np.maximum(L - need - 2 * _GRAIN, 0.0)
    start = u * slack                                             # random analysis start (float, unpadded)
    pad = int(math.ceil(max(need.max() - L, 0))) + 4 * _GRAIN + _TOL + 8

    # LF: frequency scaling (resampling of the shaft-locked part)
    xlp = _pad_sym(x_lf, pad, pad)
    t_in = np.arange(xlp.shape[1]) - pad
    tq = start[:, None] + r[:, None] * np.arange(L)[None, :]
    y_lf = _spline_rows(t_in, xlp, tq)
    y_lf = _filt(y_lf, (1 - m_hf)[None, :], f)                    # remove pad-junction leakage

    # HF: pitch-preserving time-scale modification
    xhp = _pad_sym(x_hf, pad, pad)
    y_hf = _wsola(xhp, start + pad, r, L)

    # Spectral envelope of the result.  The transmission path is fixed, so the target envelope is the input's
    # (smoothed) envelope: frequency-scaled by r for the shaft-locked LF part, unchanged for VLF and HF,
    # times the speed-dependent gains.  The fine structure (new impact / shaft rates) comes from the
    # resampled / TSM signals; this step removes splice noise, the incoherent-sum dip at the crossover and
    # keeps the DAQ anti-alias roll-off.
    Ysum = x_vlf + y_lf + y_hf
    hw = np.hanning(L)[None, :]
    lPin = _lsmooth(np.abs(np.fft.rfft(Z * hw, axis=1)) ** 2)
    lPout = _lsmooth(np.abs(np.fft.rfft(Ysum * hw, axis=1)) ** 2)
    lPin_s = np.stack([np.interp(f / r[i], f, lPin[i]) for i in range(n)]) - lr   # frequency-scaled envelope
    T = [lPin + _E_VLF * jt[:, 2:3] * lr, lPin_s + _E_LF * jt[:, 0:1] * lr, lPin + _E_HF * jt[:, 1:2] * lr]
    wm = np.stack([m_vlf, m_lf, m_hf]) ** 2
    wm /= wm.sum(0, keepdims=True)
    Tmax = np.maximum(np.maximum(T[0], T[1]), T[2])
    lT = Tmax + np.log(sum(wm[i][None, :] * np.exp(T[i] - Tmax) for i in range(3)) + 1e-300)
    Hf = np.exp(0.5 * np.clip(lT - lPout, -30, 6))
    Y = _filt(Ysum, Hf, f) + mu
    return Y.astype(np.float32)


def _filt(y, Hf, f, P=256):
    """Zero-phase filtering of each row by its own gain curve Hf (given on grid f), with reflection padding."""
    n, L = y.shape
    yp = np.pad(y, ((0, 0), (P, P)), mode='reflect')
    f2 = np.fft.rfftfreq(L + 2 * P, 1.0 / FS)
    pos = np.clip(f2 / (f[1] - f[0]), 0, len(f) - 1.000001)
    i0 = pos.astype(np.int64)
    w1 = pos - i0
    H2 = Hf[:, i0] * (1 - w1) + Hf[:, i0 + 1] * w1
    return np.fft.irfft(np.fft.rfft(yp, axis=1) * H2, L + 2 * P, axis=1)[:, P:P + L]


def _lsmooth(P):
    """Log-power spectral envelope: narrow smoothing below ~1 kHz (shaft lines), wide above (resonances)."""
    f = np.arange(P.shape[1]) * FS / (2 * (P.shape[1] - 1))
    w = np.clip((f - _F_C) / _W_C + 0.5, 0, 1)[None, :]
    return (1 - w) * np.log(_smooth(P, _SMW // 8) + 1e-20) + w * np.log(_smooth(P, _SMW) + 1e-20)


def _smooth(P, width=_SMW):
    k = np.hanning(width + 2)[1:-1]
    k /= k.sum()
    Pp = np.pad(P, ((0, 0), (width, width)), mode='reflect')
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode='same'), 1, Pp)[:, width:-width]


def _spline_rows(t_in, xlp, tq):
    out = np.empty(tq.shape)
    for i in range(xlp.shape[0]):
        out[i] = CubicSpline(t_in, xlp[i])(tq[i])
    return out
