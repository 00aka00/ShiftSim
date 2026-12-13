"""Physics simulator of a shaft-speed change for HUSTbearing vibration windows.

Source-filter model:  x(t) = [speed-locked excitation e(t)] * [fixed structural path h] (+ fixed DAQ filter)
  1. time-scale the window by rho = rpm_to / rpm_from (band-limited FFT interpolation) -> every
     speed-locked rate moves: shaft harmonics, BPFO/BPFI/BSF/FTF impact repetition, AM at f_r / cage rate;
  2. put the fixed structural resonances back where they were: above a crossover (~1 kHz) multiply the
     spectrum by the ratio of smoothed magnitude spectra (original / time-scaled); the fine line structure
     (repetition rates, sidebands) keeps its new spacing while the resonance envelope stays fixed;
  3. the DAQ anti-alias roll-off band (> ~0.78 Nyquist, and the band emptied by compression) is kept as is;
  4. speed-dependent amplitude law, gain rho**beta(f): rotor-dynamic content below ~0.5 kHz (shaft
     harmonics) grows ~rho^5 relative to the impact band (~rho^1); fitted to the 70/75/80 Hz source data.
     beta of the low band is jittered per window (its growth differs between mountings/classes);
  5. small seeded jitter of the speed ratio (slip uncertainty) and random crop offset.
"""
import numpy as np

FS = 25600.0
_BF = np.array([0.0, 500.0, 900.0, 12800.0])   # Hz
_BB = np.array([5.0, 5.0, 1.0, 1.0])            # amplitude exponent vs frequency
_BB_SD = 2.5          # per-window jitter of the low-band exponent
_F_CROSS = 1000.0     # below: speed-locked content (pure time scaling); above: fixed resonances
_SMOOTH_HZ = 200.0    # spectral smoothing width for the resonance envelope
_F_TOP = 0.78         # fraction of Nyquist above which the original content is kept (anti-alias region)
_SLIP_SD = 0.003      # relative jitter of the speed ratio


def _smooth(a, w):
    """Moving average along the last axis with mirrored ends."""
    pad = np.concatenate([a[w - 1:0:-1], a, a[-2:-w - 1:-1]])
    c = np.cumsum(np.concatenate([[0.0], pad]))
    m = (c[w:] - c[:-w]) / w
    h = w // 2
    return m[w - 1 - h:w - 1 - h + a.shape[0]]


def _time_scale(x, rho, off):
    """y[n] = x(rho*n + off), band-limited interpolation on a mirror-extended (smoothly periodic) copy."""
    n = x.shape[0]
    ext = np.concatenate([x[::-1], x, x[::-1]])
    reps = int(np.ceil(rho)) + 1
    ext = np.tile(ext, reps)
    L = ext.shape[0]
    M = int(round(L / rho))
    E = np.fft.rfft(ext)
    K = min(E.shape[0], M // 2 + 1)
    Y = np.zeros(M // 2 + 1, dtype=complex)
    Y[:K] = E[:K]
    y = np.fft.irfft(Y, n=M) * (M / L)
    start = int(round((n + off) / rho))
    return y[start:start + n]


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    n_win, n = X.shape
    rng = np.random.default_rng(seed)
    r_from = float(from_cond.get("rpm", 59.4 * from_cond["set_hz"]))
    r_to = float(to_cond.get("rpm", 59.4 * to_cond["set_hz"]))
    rho0 = r_to / r_from
    dc = X.mean(1, keepdims=True)
    x = X - dc
    out = np.empty_like(x)
    f = np.fft.rfftfreq(n, 1.0 / FS)
    win = np.hanning(n)
    w = max(3, int(round(_SMOOTH_HZ / (FS / n))))
    ftop = min(_F_TOP, 0.92 * rho0) * FS / 2
    top = np.clip((f - ftop) / (0.05 * FS / 2), 0.0, 1.0)
    hi = np.clip((f - 0.7 * _F_CROSS) / (0.6 * _F_CROSS), 0.0, 1.0)   # crossover weight
    lo = np.interp(f, _BF, (_BB - _BB[-1]) / (_BB[0] - _BB[-1]))        # 1 in low band, 0 in impact band
    for i in range(n_win):
        if rho0 == 1.0:
            out[i] = x[i]
            continue
        rho = rho0 * (1.0 + _SLIP_SD * rng.standard_normal())
        span = max(0.0, n - n * rho)
        off = rng.uniform(0.0, span)
        b_low = np.clip(_BB[0] + _BB_SD * rng.standard_normal(), 1.0, 10.0)
        xi = x[i]
        y = _time_scale(xi, rho, off)
        Xf = np.fft.rfft(xi)
        Y = np.fft.rfft(y)
        Ex = np.sqrt(_smooth(np.abs(np.fft.rfft(xi * win)) ** 2, w)) + 1e-12
        Ey = np.sqrt(_smooth(np.abs(np.fft.rfft(y * win)) ** 2, w)) + 1e-12
        H = np.exp(hi * np.log(np.clip(Ex / Ey, 0.03, 30.0)))
        Y = Y * H * (1 - top) + Xf * top
        beta = _BB[-1] + lo * (b_low - _BB[-1])
        out[i] = np.fft.irfft(Y * rho ** beta, n=n)
    return (out + dc).astype(np.float32)
