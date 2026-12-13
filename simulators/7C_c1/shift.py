"""Physics simulator of an operating-condition change (speed / torque / radial force) for PU bearing vibration.

Signal model (per window, fs = 64 kHz):
  x = L + B + H
  L  (< ~1 kHz)   speed-locked tones (shaft / fault-rate harmonics)      -> time-scaled with the speed ratio
  B  (1-12 kHz)   structural resonances excited by rolling/fault impacts -> carrier (resonance) kept fixed,
                                                                           impact envelope time-scaled
  H  (> 12 kHz)   electrical / sensor floor incl. ~51 Hz EMI bursts      -> untouched (condition independent)
Mechanical power above the white floor scales as rpm^beta(f) * F_radial^gamma(f) * T^tau (fitted / physics).
"""
import math
import numpy as np
from scipy.ndimage import map_coordinates

FS = 64000.0
F_L = (800.0, 1200.0)       # crossover low band -> resonance band
F_H = (11500.0, 12500.0)    # crossover resonance band -> floor band
F_FLOOR = (13000.0, 30000.0)
ENV_LP = 1500.0             # impact-envelope bandwidth (Hz)

# power exponent of the mechanical (above-floor) part vs. shaft speed, fitted on load8 <-> load9
BETA_F = [100.0, 400.0, 1000.0, 1500.0, 2500.0, 3500.0, 4500.0, 5500.0, 7000.0, 9000.0, 11000.0, 12000.0]
BETA_V = [4.0, 3.6, 1.9, 3.9, 4.3, 4.4, 4.5, 3.5, 4.1, 4.8, 5.0, 4.6]
# radial force: impact amplitude ~ Q^(5/6) (Hertz impact energy), rolling noise ~ Q^(1/3)
#  -> mechanical amplitude ~ F^0.6 above 1 kHz (power exponent 1.2); low-frequency shaft tones unaffected
GAMMA_HF = 1.2
TAU = 0.0                   # torque: no measurable effect between 0.1 and 0.7 Nm (load6 vs load8)
SLIP0 = 0.01                # ball/cage slip at 1000 N, grows as F^-0.5 at lighter load
JIT = 0.004                 # random speed jitter (relative) per window, grows with slip
BAND_JIT_DB = 0.75          # random smooth band-gain jitter (dB)


def _seed_of(x, seed):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    w = (np.arange(u.size, dtype=np.uint64) % np.uint64(7919)) + np.uint64(1)
    h = int((u * w).sum() % np.uint64(4294967291))
    return [int(seed) & 0x7FFFFFFF, h]


def _ramp(f, a, b):
    return np.clip((f - a) / (b - a), 0.0, 1.0) ** 2 * (3 - 2 * np.clip((f - a) / (b - a), 0.0, 1.0))


def _smooth_rows(P, sig_bins):
    k = np.arange(-3 * sig_bins, 3 * sig_bins + 1)
    g = np.exp(-0.5 * (k / sig_bins) ** 2)
    g /= g.sum()
    Pp = np.pad(P, ((0, 0), (len(k) // 2, len(k) // 2)), mode="reflect")
    out = np.empty_like(P)
    for i in range(P.shape[0]):
        out[i] = np.convolve(Pp[i], g, mode="valid")
    return out


def _slip(c):
    return SLIP0 * math.sqrt(1000.0 / max(float(c["force_n"]), 50.0)) * math.sqrt(0.7 / max(float(c["torque_nm"]), 0.05)) ** 0.5


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[None]
    n, N = X.shape
    x = X.astype(np.float64)
    mu = x.mean(1, keepdims=True)
    x = x - mu
    f = np.fft.rfftfreq(N, 1.0 / FS)
    wL = 1.0 - _ramp(f, *F_L)
    wH = _ramp(f, *F_H)
    wB = 1.0 - wL - wH
    Xf = np.fft.rfft(x, axis=1)

    fl = (f >= F_FLOOR[0]) & (f < F_FLOOR[1])
    N0 = (np.abs(Xf[:, fl]) ** 2).mean(1, keepdims=True)          # white floor level (per bin)

    l = np.fft.irfft(Xf * wL, n=N, axis=1)
    h = np.fft.irfft(Xf * wH, n=N, axis=1)
    A = np.zeros((n, N), dtype=complex)                            # analytic signal of resonance band
    A[:, :len(f)] = Xf * wB
    A[:, 1:len(f)] *= 2.0
    if N % 2 == 0:
        A[:, len(f) - 1] *= 0.5
    a = np.fft.ifft(A, axis=1)
    e = np.abs(a)
    fe = np.fft.fftfreq(N, 1.0 / FS)
    es = np.real(np.fft.ifft(np.fft.fft(e, axis=1) * np.exp(-0.5 * (fe / ENV_LP) ** 2), axis=1))
    es = np.maximum(es, 0.05 * e.mean(1, keepdims=True) + 1e-12)
    c = a / es                                                     # resonance carrier (fixed frequencies)

    v0, v1 = float(from_cond["rpm"]), float(to_cond["rpm"])
    F0, F1 = float(from_cond["force_n"]), float(to_cond["force_n"])
    T0, T1 = float(from_cond["torque_nm"]), float(to_cond["torque_nm"])
    s0, s1 = _slip(from_cond), _slip(to_cond)
    r_nom = (v1 / v0) * (1.0 - s1) / (1.0 - s0)

    beta = np.interp(f, BETA_F, BETA_V)
    gam = GAMMA_HF * _ramp(f, 300.0, 1000.0)
    gpow_det = np.exp(beta * math.log(v1 / v0) + gam * math.log(max(F1, 1.0) / max(F0, 1.0))
                      + TAU * math.log(max(T1, 1e-3) / max(T0, 1e-3)))
    same = abs(v1 - v0) < 1e-9 and abs(F1 - F0) < 1e-9 and abs(T1 - T0) < 1e-9

    tt = np.arange(N, dtype=np.float64)
    out = np.empty((n, N), dtype=np.float64)
    M2 = np.empty((n, len(f)), dtype=complex)
    gp = np.empty((n, len(f)))
    for i in range(n):
        rng = np.random.default_rng(_seed_of(X[i], seed))
        jit = 0.0 if same else JIT * (1.0 + 50.0 * abs(s1 - s0))
        r = r_nom * (1.0 + jit * rng.standard_normal())
        # slow random speed fluctuation (slip / speed-control ripple) as a smooth time warp
        ph = rng.uniform(0, 2 * math.pi, 3)
        warp = jit * N / (2 * math.pi) * sum(np.sin(2 * math.pi * (k + 1) * tt / N + ph[k]) / (k + 1) ** 2 for k in range(3))
        p = N / 2.0 + r * (tt - N / 2.0) + (0.0 if same else 1.0) * warp
        l2 = map_coordinates(l[i], [p], order=3, mode="grid-wrap")
        e2 = map_coordinates(es[i], [p], order=3, mode="grid-wrap")
        b2 = np.real(e2 * c[i])
        M2[i] = np.fft.rfft(l2 + b2)
        bj = 0.0 if same else BAND_JIT_DB * np.interp(f, np.linspace(0, FS / 2, 9), rng.standard_normal(9))
        gp[i] = gpow_det * 10.0 ** (bj / 10.0)
    S = _smooth_rows(np.abs(M2) ** 2, 6)
    exc = np.maximum(S - N0, 0.0)
    G = np.sqrt((gp * exc + np.minimum(S, N0)) / np.maximum(S, 1e-20))
    G = np.clip(G, 0.03, 30.0)
    out = np.fft.irfft(M2 * G, n=N, axis=1) + h + mu
    return out.astype(np.float32)
