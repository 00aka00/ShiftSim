"""Physics simulator of a speed (motor set-frequency) change for HUST ER-16K bearing vibration windows.

Model:  x(t) = shaft/structural low-frequency part  +  resonance-filtered impact/noise part.
  * every speed-locked event (shaft harmonics, BPFO/BPFI/BSF impact trains, f_r and cage modulation)
    is time-compressed by the shaft-speed ratio r = f_r,to / f_r,from  (order-domain time warp);
  * structural resonances do NOT move: above a crossover frequency the spectral envelope of the
    warped window is re-equalised to the spectral envelope of the source window (resonance map kept);
  * amplitudes grow with speed, much faster for the shaft-rate / low-frequency part than for the
    resonance band (exponents fitted to the 65/70/75 Hz source domains), and inside the resonance band
    the stationary background grows faster than the fault impacts.
"""
import math
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d

FS = 25600.0
N = 3200
SLIP = 0.99            # shaft frequency ~ 0.99 x set frequency (2-pole motor)
F_X1, F_X2 = 700.0, 1400.0   # crossover: below F_X1 lines move with speed, above F_X2 resonances stay
SMOOTH_HZ = 120.0            # width of the spectral-envelope smoother (resonances, not fault lines)
EXP_LOW = 8.0                # amplitude ~ speed^EXP_LOW for the shaft-rate part (< F_LOW)
EXP_HIGH = 4.5               # amplitude ~ speed^EXP_HIGH for the resonance band background
EXP_IMP = 1.5                # amplitude ~ speed^EXP_IMP for fault impacts (envelope peaks)
F_LOW = 450.0
RES_ON = True
# rig transmissibility (dB) seen by shaft-rate lines, knots 40..700 Hz every 20 Hz; fitted jointly with
# EXP_LOW to the 1x..9x shaft-harmonic levels of classes 0-7 at 65/70/75 Hz (broad mode ~200-260 Hz)
HDB = [-17.8, -15.0, -12.2, -8.4, -3.7, 1.9, 7.4, 11.8, 15.1, 16.9, 17.1, 16.1, 13.9, 11.1, 8.9, 7.4, 6.1, 4.5, 2.6, 0.8, -0.4, -0.6, -0.4, -0.9, -1.9, -3.1, -4.5, -6.0, -7.2, -8.2, -9.8, -11.7, -13.8, -15.9]
IMP_SPLIT = True
ENV_SMOOTH = 8.0             # samples (~0.3 ms) envelope smoothing
IMP_LO, IMP_HI = 1.5, 3.0     # envelope / median-envelope thresholds of the impact mask


def _shaft_hz(c):
    if c.get("rpm"):
        return float(c["rpm"]) / 60.0
    return SLIP * float(c["set_hz"])


def _frf(fq, fn, q):
    u = fq / fn
    return 1.0 / np.sqrt((1 - u * u) ** 2 + (u / q) ** 2)


def _extend(x, L, m=128):
    """Continue window x to length L by WSOLA-style splicing of its own best-matching segments."""
    out = x.copy()
    xc = x - x.mean()
    while len(out) < L:
        tail = out[-m:] - out[-m:].mean()
        need = L - len(out)
        hi = max(m + 1, N - min(need, N // 2))
        # normalised cross-correlation of the tail with every candidate position s (segment xc[s-m:s])
        c = np.correlate(xc[: hi], tail, mode="valid")          # c[j] ~ xc[j:j+m] . tail
        e = np.sqrt(np.convolve(xc[: hi] ** 2, np.ones(m), mode="valid")) + 1e-12
        sc = c / e
        sc[: 1] = -np.inf
        s = int(np.argmax(sc)) + m                               # continue from sample s
        seg = x[s: s + min(need, N - s)]
        k = 32
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, k + 1) / (k + 1))
        out[-k:] = (1 - w) * out[-k:] + w * x[s - k: s]          # cross-fade over the matched overlap
        out = np.concatenate([out, seg])
    return out[:L]


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    n = X.shape[0]
    f0, f1 = _shaft_hz(from_cond), _shaft_hz(to_cond)
    r = f1 / f0
    if abs(r - 1.0) < 1e-6:
        return X.astype(np.float32)
    fr = Fraction(r).limit_denominator(64)
    up, down = fr.denominator, fr.numerator          # output sample k  <- input sample k * down/up
    rr = down / up
    L = int(math.ceil(N * rr)) + 64
    mu = X.mean(1, keepdims=True)
    Xc = X - mu
    # --- 1. order-domain time warp (repetition and modulation rates scale with shaft speed)
    Xe = np.stack([_extend(x, L) for x in Xc]) if L > N else Xc
    Y = resample_poly(Xe, up, down, axis=1, padtype="line")[:, :N]
    # --- 2. keep resonances: re-equalise the spectral envelope above the crossover
    f = np.fft.rfftfreq(N, 1 / FS)
    w = np.hanning(N)
    sig = SMOOTH_HZ / (FS / N)
    S0 = gaussian_filter1d(np.abs(np.fft.rfft(Xc * w, axis=1)) ** 2, sig, axis=1, mode="nearest")
    YF = np.fft.rfft(Y, axis=1)
    S1 = gaussian_filter1d(np.abs(np.fft.rfft(Y * w, axis=1)) ** 2, sig, axis=1, mode="nearest")
    G = np.sqrt((S0 + 1e-12 * S0.mean(1, keepdims=True)) / (S1 + 1e-12 * S0.mean(1, keepdims=True)))
    G = np.clip(G, 0.05, 20.0)
    blend = np.clip((f - F_X1) / (F_X2 - F_X1), 0.0, 1.0)
    blend = 0.5 - 0.5 * np.cos(np.pi * blend)
    G = 1.0 + blend * (G - 1.0)
    # band beyond the warped Nyquist (r > 1): fill with the source spectrum at those frequencies
    XF = np.fft.rfft(Xc, axis=1)
    fny = 0.5 * FS / rr
    hole = f > 0.97 * fny
    YF = YF * G
    if hole.any():
        YF[:, hole] = XF[:, hole]
    # --- 3. speed-dependent amplitudes: low-frequency shaft part grows faster than the resonance band;
    #        inside the resonance band, stationary background grows faster than the fault impacts
    t = np.clip((f - 0.5 * F_LOW) / F_LOW, 0.0, 1.0)
    hm = 0.5 - 0.5 * np.cos(np.pi * t)                     # 0 = shaft-rate band, 1 = resonance band
    # fixed structural resonance of the rig seen by the shaft harmonics (lines move across it)
    if RES_ON:
        kn = 40.0 + 20.0 * np.arange(len(HDB))
        Hr = 10.0 ** ((np.interp(f, kn, HDB) - np.interp(f / rr, kn, HDB)) / 20.0)
    else:
        Hr = 1.0
    YL = np.fft.irfft(YF * (1 - hm) * Hr * r ** EXP_LOW, n=N, axis=1)
    hb = np.fft.irfft(YF * hm, n=N, axis=1)
    if IMP_SPLIT:
        A = np.fft.fft(hb, axis=1)                          # analytic signal -> envelope
        A[:, 1:N // 2] *= 2.0
        A[:, N // 2 + 1:] = 0.0
        env = gaussian_filter1d(np.abs(np.fft.ifft(A, axis=1)), ENV_SMOOTH, axis=1, mode="wrap")
        floor = np.median(env, axis=1, keepdims=True) + 1e-12
        msk = np.clip((env / floor - IMP_LO) / (IMP_HI - IMP_LO), 0.0, 1.0)
        YH = hb * (msk * r ** EXP_IMP + (1 - msk) * r ** EXP_HIGH)
    else:
        YH = hb * r ** EXP_HIGH
    Y = YL + YH
    return (Y + mu).astype(np.float32)
