"""Working-condition simulator for PU bearing vibration: source window -> same fault at another speed / load.

x = mean + mechanical vibration + inverter EMI spikes (sparse, broadband) + white sensor noise.
Only the mechanical part changes amplitude; event timing of mechanics and of EMI bursts follows the shaft;
resonances, PWM spacing, decay rates, EMI amplitude, sensor offset and noise floor stay as they are.
"""
import math
import zlib
import numpy as np
from scipy.interpolate import CubicSpline

FS = 64000.0
N = 3200
FREQ = np.fft.rfftfreq(N, 1.0 / FS)
F_HP = 14000.0                                   # above this there is no mechanical energy in the sources
KNOTS = np.log(np.array([300., 600., 1300., 2100., 3400., 5900., 7800., 8700., 9900., 12000.]))   # resonance bands
FORCE_EXP = np.array([0.17, 0.17, 0.43, 0.0, 0.05, 0.2, 0.35, 0.1, 0.0, 0.0])   # d ln amp / d ln force (load7 vs load8)
MID = (2500.0, 7200.0)                           # contact modes that move with force
DF_FORCE = 115.0                                 # Hz per unit ln(force): 3.4 and 5.9 kHz modes
LF = np.log(np.maximum(FREQ, 100.0))


def _smooth(a, n):
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(a, n // 2, mode="reflect"), k / k.sum(), "same")[n // 2:n // 2 + len(a)]


def _split_spikes(x):
    """Sparse broadband spikes: deconvolve the high-passed signal with a sparsity constraint (debiased ISTA)."""
    mask = 1.0 / (1.0 + np.exp(-(FREQ - F_HP) / 300.0))
    h = np.fft.irfft(np.fft.rfft(x, axis=1) * mask, N, axis=1)
    sig = np.median(np.abs(h), axis=1, keepdims=True) / 0.6745
    s = np.zeros_like(x)
    for it in range(40):
        res = h - np.fft.irfft(np.fft.rfft(s, axis=1) * mask, N, axis=1)
        s = s + 1.5 * res
        lam = sig * (3.0 + 5.0 * (1.0 - it / 39.0))
        s = np.where(np.abs(s) > lam, s, 0.0)    # hard threshold keeps full spike height
    return s, sig[:, 0] / math.sqrt(1.0 - F_HP / (FS / 2))


def _time_map(m, s, rng):
    """Local stretch density (mean s): impacts are replayed at their own speed, the gaps absorb the stretch."""
    e = _smooth(np.abs(m), 97)
    q = np.quantile(e, 0.4)
    w = np.clip((e / max(q, 1e-12) - 1.5) / 1.5, 0.0, 1.0) * rng.uniform(0.5, 1.0)
    w = _smooth(np.minimum(w, 1.0), 65)
    gap = max(float(np.mean(1.0 - w)), 0.35)
    d = np.maximum(1.0 + (s - 1.0) * (1.0 - w) / gap, 0.2)
    d = d * s / d.mean()
    return np.concatenate([[0.0], np.cumsum(d)])  # output time of input sample i


def _stretch(m, tmap, t0, rng):
    """WSOLA: follow the time map without moving the resonances."""
    L, H, K = 256, 128, 48
    win = np.hanning(L + 1)[:L]
    idx = np.arange(len(m) + 1, dtype=float)
    out, nrm = np.zeros(N + 2 * L), np.zeros(N + 2 * L)
    nat = None
    hi = len(m) - L - H - 1
    for j in range(-H, N + H, H):
        tau = float(np.interp(t0 + j + L / 2, tmap, idx)) - L / 2
        p = int(round(min(max(tau, 0.0), hi)))
        if nat is not None:
            a, b = max(p - K, 0), min(p + K, hi)
            if a <= nat <= b:
                p = nat                          # plain copy: exact continuation
            else:
                ref = m[nat:nat + L]
                seg = m[a:b + L]
                cs = np.concatenate([[0.0], np.cumsum(seg * seg)])
                cor = np.correlate(seg, ref, "valid") / np.sqrt(cs[L:] - cs[:-L] + 1e-9)
                p = a + int(np.argmax(cor))
        out[j + H:j + H + L] += win * m[p:p + L]
        nrm[j + H:j + H + L] += win
        nat = p + H
    return out[H:H + N] / np.maximum(nrm[H:H + N], 1e-3)


def _resample(m, s, t0):
    return CubicSpline(np.arange(len(m)), m)((t0 + np.arange(N)) / s)


def _stretch_spikes(sp, s, t0, rng):
    """EMI bursts are locked to the (shaft-synchronous) electrical angle, PWM pulse spacing and height are not."""
    out = np.zeros(N)
    G = 128
    for j in range(0, N, G):
        p = int(round((t0 + j + G / 2) / s - G / 2)) + int(rng.integers(-12, 13))
        p = min(max(p, 0), len(sp) - G)
        out[j:j + G] = sp[p:p + G]
    return out


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    r = float(to_cond["rpm"]) / float(from_cond["rpm"])
    lf = math.log(float(to_cond["force_n"]) / float(from_cond["force_n"]))
    lt = math.log(max(float(to_cond["torque_nm"]), 0.05) / max(float(from_cond["torque_nm"]), 0.05))
    lr, s = math.log(r), 1.0 / r
    sj = math.sqrt((0.2 * lf) ** 2 + (0.35 * lr) ** 2 + (0.03 * lt) ** 2)   # transmission uncertainty (ln amp)
    mu = X.mean(axis=1, keepdims=True).astype(np.float64)
    Z = X.astype(np.float64) - mu
    SP, SIG = _split_spikes(Z)
    mid = 1.0 / (1.0 + np.exp(-(FREQ - MID[0]) / 80.0)) / (1.0 + np.exp((FREQ - MID[1]) / 80.0))
    tt = np.arange(N) / FS
    Y = np.empty((len(X), N), dtype=np.float32)
    for i in range(len(X)):
        rng = np.random.default_rng([zlib.crc32(X[i].tobytes()), int(seed) & 0x7FFFFFFF])
        F = np.fft.rfft(Z[i] - SP[i])
        n0 = SIG[i] ** 2 * N
        # --- contact modes follow the contact stiffness (force)
        if lf != 0.0:
            c = np.zeros(N, dtype=complex)
            c[:len(FREQ)] = 2.0 * F * mid
            fm = np.fft.rfft(np.real(np.fft.ifft(c) * np.exp(2j * np.pi * DF_FORCE * lf * rng.uniform(0.6, 1.4) * tt)))
            F = F * (1.0 - mid) + fm
        # --- amplitude: impact velocity ~ rpm, longer passage -> softer high-frequency excitation
        al, be = rng.uniform(0.8, 1.6), rng.uniform(-0.1, 0.45)
        lg = al * lr + be * lr * (LF - math.log(2500.0)) / math.log(2.0)
        lg = lg + np.interp(LF, KNOTS, FORCE_EXP * lf + sj * rng.standard_normal(len(KNOTS)))
        g = np.exp(np.clip(lg, -4.0, 2.0))
        # Wiener split keeps the sensor noise out of the scaled part
        pw = np.abs(F) ** 2
        ps = np.maximum(_smooth(pw, 21) - 0.8 * n0, 0.0)
        M = F * np.sqrt(ps / (ps + n0)) * g * (FREQ < F_HP)
        nz = rng.standard_normal(N) * SIG[i]
        R = np.sqrt(n0 / (ps + n0)) * (FREQ < F_HP) + (FREQ >= F_HP)   # noise share stays at its level
        if s == 1.0:
            y = np.fft.irfft(M, N) + np.fft.irfft(np.fft.rfft(nz) * R, N) + SP[i]
        else:
            nz = np.fft.irfft(np.fft.rfft(nz) * np.maximum(R, np.sqrt(n0 / (n0 + ps * g * g))), N)
            m = np.fft.irfft(M, N)
            sp = SP[i]
            if s < 1.0:                          # shorter than the window: continue it cyclically
                k = int(math.ceil((N + 600) / (N * s))) + 1
                m, sp = np.tile(m, k), np.tile(sp, k)
            t0 = rng.uniform(0.0, max(len(m) * s - N, 0.0))
            low = np.zeros(N)
            if rng.random() < 0.35:              # spall entry/exit motion: kinematic, its frequencies follow rpm
                fc = rng.uniform(350.0, 900.0)
                W = 1.0 / (1.0 + np.exp(np.clip((np.fft.rfftfreq(len(m), 1.0 / FS) - fc) / 50.0, -50, 50)))
                ml = np.fft.irfft(np.fft.rfft(m) * W, len(m))
                m = m - ml
                low = _resample(ml, s, t0) * math.exp(rng.uniform(0.0, 0.7) * lr)
            tmap = _time_map(m, s, rng)
            y = _stretch(m, tmap, t0, rng) + low + nz + _stretch_spikes(sp, s, t0, rng)
        Y[i] = y + mu[i, 0]
    return Y
