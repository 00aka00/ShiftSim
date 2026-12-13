"""Physics simulator of a working-condition change (speed / torque / radial force) for PU bearing vibration.

Signal model of one window:  x = m_LF + m_HF + n  (+ DC offset)
  n     : broadband, spiky sensor/EMI floor, condition independent (16-32 kHz kept, rebuilt below 16 kHz by
          shifting the 16-32 kHz STFT bins down 16 kHz)
  m_HF  : defect impacts + continuous rolling noise, ringing the FIXED structural resonances (1-16 kHz)
  m_LF  : low-frequency mechanical tones (<1 kHz) whose frequencies scale with rpm
Condition change:
  speed  : impact segments (cut at envelope minima) re-placed at t*rpm_from/rpm_to, ringing unchanged; LF part
           time-rescaled; amplitudes impacts ~ rpm^2, continuous ~ rpm^1.75, LF ~ rpm^0.8 (fitted load8<->load9)
  torque : negligible (fitted exponent ~0 on load6 vs load8)
  force  : impact force ~ Q_max ~ F_r -> impacts ~ F^b_i, b_i~U(0.6,1.4); rolling noise ~ F^b_c, b_c~U(0.2,1.0);
           narrower load zone sharpens existing shaft-rate envelope modulation; lower load -> up to 3 % slip
  The floor is kept, so the signal-to-noise ratio follows the mechanical amplitude.
"""
import math
import numpy as np
from scipy import signal

FS = 64000.0
NPS, HOP = 256, 64                      # STFT for floor / mechanical separation
F_SPLIT = 1000.0                        # LF / HF split (Hz)
A_I, A_C, A_LF = 2.0, 1.75, 0.8        # speed exponents: impacts, continuous HF, LF (fitted load8<->load9)
T_EXP = 0.0                             # torque exponent (fitted ~0 on load6 vs load8)
B_I_LO, B_I_HI = 0.6, 1.4               # radial-force exponent of impacts (impact force ~ Q_max ~ F_r), randomised
B_C_LO, B_C_HI = 0.2, 1.0               # radial-force exponent of continuous rolling noise, randomised
SLIP = 0.03                             # extra cage/ball slip per unit log force decrease (max, randomised)
B_LF = 0.5                              # radial-force exponent of LF part
IMP_LO, IMP_W = 2.0, 3.0                # envelope/median thresholds that mark an impact
JIT = 0.1                               # log-amplitude jitter
AM_GAMMA = 0.3                          # load-zone sharpening per unit log force ratio


def _row_seed(x, seed):
    h = int(abs(float(np.sum(np.abs(x[::7])))) * 1000.0) % 2147483647
    return [int(seed) % 2147483647, h]


def _stft(x):
    return signal.stft(x, fs=FS, window="hann", nperseg=NPS, noverlap=NPS - HOP, boundary="even", padded=True)


def _istft(S, n):
    _, y = signal.istft(S, fs=FS, window="hann", nperseg=NPS, noverlap=NPS - HOP, boundary=True)
    return y[:n]


def _smooth(e, w):
    k = np.hanning(w + 2)[1:-1]
    k /= k.sum()
    h = min(w // 2 + 1, len(e) - 1)
    ep = np.pad(e, h, mode="reflect")
    return np.convolve(ep, k, mode="same")[h:h + len(e)]


def _relocate(m, s, fr_from, rng):
    """Re-place impact segments of m (HF mechanical part) at times scaled by 1/s (s = rpm_to/rpm_from)."""
    n = len(m)
    reps = int(math.ceil(s)) + 2
    off = int(rng.integers(0, n))
    src = np.tile(np.roll(m, -off), reps)
    env = _smooth(np.abs(signal.hilbert(src)), 32)
    G = max(int(0.8 * FS / (4.95 * fr_from)), 64)        # ~ one inner-race impact period
    need = int(n * s) + 2 * G
    b = [G]
    while b[-1] < need and b[-1] + G < len(src) - G:
        c = b[-1] + G
        lo, hi = c - G // 2, c + G // 2
        b.append(lo + int(np.argmin(env[lo:hi])))
    r = 16
    out = np.zeros(n + 2 * G + 2 * r)
    ramp = np.sin(0.5 * np.pi * (np.arange(2 * r) + 0.5) / (2 * r)) ** 2
    for j in range(len(b) - 1):
        a0, a1 = b[j] - r, b[j + 1] + r
        seg = src[a0:a1].copy()
        w = np.ones(len(seg))
        w[:2 * r] = ramp
        w[-2 * r:] = ramp[::-1]
        p = int(round((b[j] - G) / s))        # buffer index = output time + r
        if p >= len(out):
            break
        L = min(len(seg), len(out) - p)
        out[p:p + L] += (seg * w)[:L]
    return out[r:r + n]


def _rescale_lf(m, s):
    """m(t) -> m(t*s) using an even (mirror) extension so no jump appears at the wrap point."""
    n = len(m)
    ext = np.concatenate([m, m[::-1]])
    t = (np.arange(n) * s) % (2 * n)
    return np.interp(t, np.arange(2 * n + 1), np.concatenate([ext, ext[:1]]))


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    n, L = X.shape
    r0, r1 = float(from_cond["rpm"]), float(to_cond["rpm"])
    q0, q1 = max(float(from_cond["torque_nm"]), 1e-3), max(float(to_cond["torque_nm"]), 1e-3)
    F0, F1 = max(float(from_cond["force_n"]), 1.0), max(float(to_cond["force_n"]), 1.0)
    s = r1 / r0
    fr0, fr1 = r0 / 60.0, r1 / 60.0
    lf = math.log(F1 / F0)
    mu = X.mean(1, keepdims=True)
    x = X - mu
    f, _, S = _stft(x)
    P = np.abs(S) ** 2 + 1e-20
    band = (f > 16000) & (f < 30000)
    N0 = np.median(P[:, band, :], axis=1, keepdims=True) / math.log(2.0)    # floor level per frame (spiky EMI)
    kh = int(np.argmin(np.abs(f - FS / 4)))                                # bin of 16 kHz
    wlf = 1.0 / (1.0 + (f / F_SPLIT) ** 8)                                    # smooth LF weight
    wlf = wlf[None, :, None]
    Y = np.empty_like(x)
    for i in range(n):
        rng = np.random.default_rng(_row_seed(x[i], seed))
        b_i = rng.uniform(B_I_LO, B_I_HI)
        b_c = rng.uniform(B_C_LO, B_C_HI)
        jit = math.exp(JIT * rng.standard_normal())
        tq = (q1 / q0) ** T_EXP
        g_i = (s ** A_I) * tq * math.exp(b_i * lf) * jit          # impulsive (defect impacts)
        g_c = (s ** A_C) * tq * math.exp(b_c * lf) * jit          # continuous rolling / structural noise
        g_lf = (s ** A_LF) * math.exp(B_LF * lf) * jit
        se = s * (1.0 - SLIP * max(-lf, 0.0) * rng.uniform())   # impact-rate factor incl. load-dependent slip
        Pi, Si, Ni = P[i], S[i], N0[i]
        w = np.clip((Pi / Ni - 2.0) / 4.0, 0.0, 1.0)              # mechanical-dominance of a TF bin
        w[kh:] = 0.0
        Pm = np.maximum(Pi - Ni, 0.0) * w
        M = Si * np.sqrt(Pm / Pi)
        # broadband sensor/EMI floor: 16-32 kHz kept as recorded; below 16 kHz rebuilt by shifting the
        # 16-32 kHz STFT bins down by 16 kHz (phase-exact for hop 64), so spike timing/shape is kept
        Nf = Si.copy()
        Nf[1:kh] = Si[kh + 1:2 * kh]
        Nf[0] = 0.0
        nz = _istft(Nf, L)
        m_lf = _istft(M * wlf[0], L)
        m_hf = _istft(M * (1 - wlf[0]), L)
        e = _smooth(np.abs(signal.hilbert(m_hf)), 32)
        wi = np.clip((e / (np.median(e) + 1e-12) - IMP_LO) / IMP_W, 0.0, 1.0)
        m_hf = m_hf * (g_c + (g_i - g_c) * wi)
        if abs(s - 1.0) > 1e-9:
            m_lf = _rescale_lf(m_lf, s)
        if abs(se - 1.0) > 1e-9:
            m_hf = _relocate(m_hf, se, fr0, rng)
        y = nz + g_lf * m_lf + m_hf
        if lf < 0 and AM_GAMMA > 0:
            # narrower load zone: sharpen the existing slow (shaft-rate) envelope modulation of the HF part
            env = _smooth(np.abs(signal.hilbert(m_hf)), int(FS / (3.05 * fr1)))
            en = env / (env.mean() + 1e-12)
            y = y + m_hf * (np.clip(en, 0.2, 5.0) ** (AM_GAMMA * (-lf)) - 1.0)
        Y[i] = y
    return (Y + mu).astype(np.float32)
