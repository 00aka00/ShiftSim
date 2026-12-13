"""Working-condition simulator for rolling-bearing vibration: kinematic excitation x fixed structure + sensor noise.

x(t) = h(t; force) * e(theta(t)) + n(t)
  e : excitation, a function of shaft ANGLE -> its time axis scales with rpm (impact rate, modulation, pulse width)
  h : structural resonances, fixed in Hz, slightly stiffened (frequency, gain) by the radial force
  n : impulsive broadband electrical interference, independent of load -> absolute level kept
"""
import zlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

FS, N, NFFT = 64000.0, 3200, 16384
F = np.fft.rfftfreq(NFFT, 1.0 / FS)
F_VIB = 13000.0                    # above: no structural response, only interference
# force sensitivity (400 N -> 1000 N): resonance stretch and level change (dB) at knots (Hz)
KN = np.array([300.0, 1300.0, 2100.0, 3300.0, 5000.0, 5900.0, 7800.0, 9900.0, 12500.0])
WARP = np.array([0.0, 0.008, 0.02, 0.045, 0.03, 0.022, 0.005, 0.0, 0.0])
GAIN = np.array([0.0, 2.5, 0.3, 0.8, 0.5, 1.8, 2.8, 0.0, 0.0])
REF_LNF = float(np.log(1000.0 / 400.0))


def _rng(x, seed):                 # randomness is a function of (window content, seed) only
    return np.random.default_rng([zlib.crc32(np.ascontiguousarray(x, dtype=np.float32).tobytes()), int(seed)])


def _band(X, lo=None, hi=None):    # zero-phase smooth band selection on an rfft spectrum, 500 Hz skirts
    f = np.fft.rfftfreq(2 * (X.shape[-1] - 1), 1.0 / FS)
    g = np.ones_like(f)
    if lo is not None:
        g = g / (1.0 + np.exp(-(f - lo) / 150.0))
    if hi is not None:
        g = g / (1.0 + np.exp((f - hi) / 150.0))
    return X * g


def _minphase(logmag):             # minimum-phase spectrum from a log magnitude (cepstral folding)
    c = np.fft.irfft(logmag, NFFT)
    c[1:NFFT // 2] *= 2.0
    c[NFFT // 2 + 1:] = 0.0
    return np.exp(np.fft.rfft(c))


def _envelope(x):                  # smooth power spectrum (per unit: mean |X|^2 of the window)
    P = np.abs(np.fft.rfft(x * np.hanning(N) * np.sqrt(8.0 / 3.0), NFFT)) ** 2
    return gaussian_filter1d(P, 70.0 / (FS / NFFT)) + 1e-12


def _interference(x, rate, rng):
    """Broadband impulsive interference: measured above F_VIB, replicated below it; optionally re-timed."""
    ha = hilbert(np.fft.irfft(_band(np.fft.rfft(x), lo=F_VIB), N))
    if rate == 1.0:
        t = np.arange(N) / FS
        low = np.real(ha * np.exp(-2j * np.pi * F_VIB * t))
        low = np.fft.irfft(_band(np.fft.rfft(low), hi=F_VIB), N)
        return ha.real + low
    env = np.abs(ha)
    pos = np.arange(N) * rate
    pos = np.abs((pos + rng.uniform(0, max(0.0, N - 1 - pos[-1]))) % (2 * N - 2))
    pos = np.where(pos > N - 1, 2 * N - 2 - pos, pos)
    w = rng.standard_normal(N) * np.interp(pos, np.arange(N), env)
    return w * np.sqrt((env ** 2).mean() / 2.0 * (FS / 2) / (FS / 2 - F_VIB) / max((w ** 2).mean(), 1e-20))


def _one(x, a, dlnF, seed):
    rng = _rng(x, seed)
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean()
    x = x - mean
    la, speed = np.log(a), abs(a - 1.0) > 0.005
    P = _envelope(x)
    hf = (F > 14000.0) & (F < 31000.0)
    floor = P[hf].mean()
    noise_rate = 1.0
    # ---- target transfer magnitude -------------------------------------------------
    src = F / (1.0 + np.interp(F, KN, WARP) * dlnF / REF_LNF)          # contact stiffening
    Pv = np.maximum(P - floor, 0.02 * P)                                # structure-borne part only
    dB = np.interp(F, KN, GAIN) * dlnF / REF_LNF
    sd = 2.5 * min(1.0, abs(la) / 0.5 + abs(dlnF) / REF_LNF) if (speed or abs(dlnF) > 0.05) else 0.0
    dB = dB + np.interp(F, KN, sd * rng.standard_normal(len(KN)))       # unknown transmission change
    amp = 1.0
    if speed:
        u = rng.uniform(0.0, 1.0)                                       # low-frequency hump: pulse shape or mode?
        s = np.interp(F, [500.0, 1800.0], [a ** u, 1.0])
        src = src / s * (1.0 + 0.01 * rng.standard_normal())
        amp = a ** rng.uniform(0.5, 1.7)                                # vibration level ~ speed^q
        tilt = rng.uniform(-0.1, 0.5)                                   # longer contact pulses -> less HF
        dB = dB + 20.0 * np.log10(a) * tilt * np.log2(np.maximum(F, 500.0) / 3000.0)
        if rng.uniform() < 0.35:                                        # interference rate possibly shaft-locked
            noise_rate = a
    logT = 0.5 * np.log(np.interp(src, F, Pv)) + dB * np.log(10.0) / 20.0
    logS = 0.5 * np.log(P)
    X = np.fft.rfft(x, NFFT)
    if not speed:
        if abs(dlnF) < 0.05:
            return x + mean
        ratio = np.clip(logT - 0.5 * np.log(Pv), -1.6, 1.6)
        y = np.fft.irfft(X * _minphase(ratio * np.interp(F, [F_VIB, F_VIB + 1000.0], [1.0, 0.0])), NFFT)[:N]
        return y + mean
    # ---- excitation in the angle domain ---------------------------------------------
    r = np.fft.irfft(X / _minphase(logS), NFFT)[:N]
    a = a * (1.0 + 0.01 * rng.uniform(-1.0, 1.0))                       # slip / speed tolerance
    need = int(np.ceil(N * a)) + 2
    if need > N:                                                        # speed-up: continue by mirroring
        r = np.concatenate([r, r[-2::-1]] * int(np.ceil(need / (2 * N - 1) + 0.01)))
    L = int((len(r) - 1) / a)
    R = np.fft.rfft(r * 1.0, NFFT)
    if a > 1.0:
        R = _band(R, hi=0.45 * FS / a)
    r = np.fft.irfft(R, NFFT)[:len(r)] if len(r) <= NFFT else r
    rt = np.interp(np.arange(L) * a, np.arange(len(r)), r)
    # impact/background balance with speed
    gam = rng.uniform(-0.1, 0.5)
    e = np.sqrt(gaussian_filter1d(rt ** 2, 30.0)) + 1e-12
    rt = rt * np.clip(e / np.median(e), 0.3, 10.0) ** gam
    level = np.sqrt((r ** 2).mean())
    if a < 1.0:                                                         # refill band emptied by the dilation
        fc = F_VIB * a
        nf = 2 * (L // 2)
        rt = rt[:nf]
        f = np.fft.rfftfreq(nf, 1.0 / FS)
        if F_VIB - fc > 1200.0:
            ana, tt = hilbert(rt), np.arange(nf) / FS
            A = _band(np.fft.rfft(rt), hi=fc)
            pa = (np.abs(A[(f > 0.1 * fc) & (f < 0.9 * fc)]) ** 2).mean()
            lo = fc
            while lo < F_VIB - 1.0:                                     # one pass for ratios >= 0.5, more below
                hi = min(lo + fc, F_VIB)
                up = np.real(ana * np.exp(2j * np.pi * (hi - fc) * tt))
                B = _band(np.fft.rfft(up), lo=lo, hi=hi)
                pb = (np.abs(B[(f > lo) & (f < hi)]) ** 2).mean()
                A = A + B * np.sqrt(pa / max(pb, 1e-20))
                lo = hi
            rt = np.fft.irfft(A, nf)
        # unit residual density: match PSD of the source residual
        rt = rt * level * np.sqrt(F_VIB / (FS / 2)) / max(np.sqrt((rt ** 2).mean()), 1e-12)
    rt = rt[:NFFT - 2 * N]
    H = _minphase(np.maximum(logT, logT.max() - 12.0))
    H = H / (1.0 + np.exp((F - F_VIB) / 150.0))
    v = np.fft.irfft(np.fft.rfft(rt, NFFT) * H, NFFT)[:len(rt)]
    # skip the filter's start-up when there is room
    room = len(v) - N
    i = int(rng.integers(0, room + 1)) if room > 0 else 0
    v = v[i:i + N]
    return amp * v + _interference(x, noise_rate, rng) + mean


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    a = float(to_cond["rpm"]) / float(from_cond["rpm"])
    dlnF = float(np.log(float(to_cond["force_n"]) / float(from_cond["force_n"])))
    return np.stack([_one(x, a, dlnF, seed) for x in X]).astype(np.float32)
