"""Physics simulator of a working-condition change (speed / radial force / torque) for PU bearing vibration windows.

Signal model per window:  x = DC + low(t) + high(t) + sensor noise
  * low  (< ~600 Hz): shaft-locked forced response (shaft harmonics, unbalance, low fault orders). Under a speed change
    its frequencies scale with rpm -> plain time resampling, amplitude ~ (rpm ratio)^2 (centrifugal/unbalance forces).
  * high (> ~600 Hz): fault impacts ringing fixed structural resonances. Under a speed change the resonance
    frequencies stay, only the impact repetition (and the f_r amplitude modulation of inner-race faults) scales with
    rpm -> transient-preserving time-scale modification (WSOLA with a warp that copies impacts at rate 1 and
    stretches/compresses the quiet parts between impacts). Impact amplitude ~ impact velocity ~ rpm ratio; slower
    impacts last longer, so the excitation spectrum gets a mild high-frequency roll-off.
  * the sensor/ADC noise floor (white, ~1.1e-7 /Hz) does not scale with speed -> it is restored after scaling,
    which lowers the signal-to-noise ratio at low speed.
  * radial force / torque change the load zone and contact stiffness -> a smooth transmission gain curve vs frequency
    (dB per band measured between the 400 N and 1000 N source domains, scaled with log(force ratio)).
"""
import math
import zlib
import numpy as np

FS = 64000.0
F_SPLIT = 600.0          # crossover low (shaft-locked) / high (resonance) band [Hz]
ALPHA_LOW = 2.0          # low band amplitude ~ rpm^2
ALPHA_HIGH = 1.0         # impact amplitude ~ rpm
KAPPA_TILT = 0.4         # excitation roll-off: gain r^(KAPPA * f / 10 kHz)
NOISE_PSD = 1.1e-7       # sensor noise floor, one-sided PSD [unit^2/Hz]
GRAIN, HOP, TOL = 128, 64, 24   # WSOLA grain length, hop, alignment tolerance [samples]
MARGIN = 16

# radial-force transmission curve: band centres [Hz] and dB change for 1000 N -> 400 N (mean over 12 classes)
F_BANDS = [200, 450, 800, 1250, 1750, 2500, 3500, 4500, 5500, 6500, 7500, 9000, 11000, 13000, 15000, 18000, 22000,
           26000, 30000]
FORCE_DB = [0.33, 0.26, -0.9, -3.14, -2.2, 1.34, -1.45, -0.85, -0.63, -3.09, -2.51, 0.26, 1.24, -0.58, -0.05, 0.1,
            0.09, 0.07, 0.17]
F_REF_LO, F_REF_HI = 400.0, 1000.0


def _force_gain(freqs, fc, tc):
    ff, ft = float(fc.get("force_n", F_REF_HI)), float(tc.get("force_n", F_REF_HI))
    if ff <= 0 or ft <= 0 or ff == ft:
        return np.ones_like(freqs)
    e = math.log(ft / ff) / math.log(F_REF_LO / F_REF_HI)
    db = np.interp(np.log(np.maximum(freqs, 1.0)), np.log(F_BANDS), FORCE_DB)
    db = db * np.clip(freqs / F_SPLIT, 0, 1)          # transmission change acts on the resonance band
    return 10.0 ** (e * db / 20.0)


def _rng(x, seed):
    h = zlib.crc32(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, h])


def _warp_positions(env, start, lin, n_out, n):
    """Analysis positions (fractional input index) for output samples 0..n_out-1.
    Quiet parts (low envelope) absorb the stretch, impacts are kept at rate 1."""
    pos = start + np.arange(lin)
    e = env[pos.astype(int) % n]
    z = e / max(np.median(e), 1e-12)
    q = 1.0 / (1.0 + (z / 2.0) ** 4)                      # ~1 between impacts, ~0 on impacts
    lam = (n_out - lin) / max(q.sum(), 1e-9)
    s = np.clip(1.0 + lam * q, 0.2, 6.0)                  # output samples per input sample
    s *= n_out / s.sum()
    t = np.concatenate([[0.0], np.cumsum(s)])
    return np.interp(np.arange(n_out), t, np.concatenate([pos, [start + lin]]))


def _wsola(xh, tau):
    """xh: (m, n) high band (circular), tau: (m, n_out) target analysis positions -> (m, n_out)."""
    m, n = xh.shape
    n_out = tau.shape[1]
    K = n_out // HOP + 2
    win = np.sin(np.pi * np.arange(GRAIN) / GRAIN) ** 2  # periodic Hann, hop N/2 -> sums to 1
    out = np.zeros((m, K * HOP + GRAIN))
    d = np.arange(-TOL, TOL + 1)
    ar = np.arange(GRAIN)
    rows = np.arange(m)[:, None, None]
    prev = None
    for k in range(K):
        t0 = k * HOP - GRAIN // 2
        tc = min(max(t0 + GRAIN // 2, 0), n_out - 1)
        target = np.rint(tau[:, tc]).astype(np.int64) - GRAIN // 2
        if prev is None:
            a = target
        else:
            nat = prev + HOP
            cand = target[:, None] + d[None, :]
            seg = xh[rows, (cand[:, :, None] + ar[None, None, :]) % n]          # (m, 2T+1, N)
            ref = xh[rows[:, :, 0], (nat[:, None] + ar[None, :]) % n]           # (m, N)
            num = np.einsum("mcn,mn->mc", seg * win, ref)
            den = np.sqrt((seg ** 2 * win).sum(-1) + 1e-12)
            a = cand[np.arange(m), np.argmax(num / den, axis=1)]
        g = xh[rows[:, :, 0], (a[:, None] + ar[None, :]) % n] * win
        out[:, k * HOP:k * HOP + GRAIN] += g
        prev = a
    return out[:, GRAIN // 2:GRAIN // 2 + n_out]


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    m, n = X.shape
    r = float(to_cond["rpm"]) / float(from_cond["rpm"])
    freqs = np.fft.rfftfreq(n, 1.0 / FS)

    dc = X.mean(1, keepdims=True)
    x = X - dc
    tt = np.arange(n) / (n - 1.0)
    ramp = x[:, :1] + (x[:, -1:] - x[:, :1]) * tt       # remove end jump so the FFT split is edge-artifact free
    Xf = np.fft.rfft(x - ramp, axis=1) * _force_gain(freqs, from_cond, to_cond)
    wl = 1.0 / (1.0 + (freqs / F_SPLIT) ** 4)
    low = np.fft.irfft(Xf * wl, n, axis=1) + ramp
    high = np.fft.irfft(Xf * (1.0 - wl), n, axis=1)
    if abs(r - 1.0) < 1e-9:
        return (low + high + dc).astype(np.float32)

    # ---- speed change ----
    lin = int(round(min(r, 50.0) * n))
    env = np.abs(high)
    ker = np.ones(GRAIN // 2) / (GRAIN // 2)
    envf = np.real(np.fft.ifft(np.fft.fft(env, axis=1) * np.fft.fft(ker, n)[None], axis=1))
    envf = np.roll(envf, -GRAIN // 4, axis=1)
    tau = np.empty((m, n))
    tl = np.empty((m, n))
    noise = np.empty((m, n))
    for i in range(m):
        rg = _rng(X[i], seed)
        span = n - lin - 2 * MARGIN - 2 * TOL - GRAIN
        start = MARGIN + TOL + GRAIN // 2 + (rg.integers(0, span + 1) if span > 0 else rg.integers(0, n))
        tau[i] = _warp_positions(envf[i], float(start), lin, n, n)
        tl[i] = start + r * np.arange(n)                   # shaft-locked band: uniform resampling
        noise[i] = rg.standard_normal(n)
    hs = _wsola(high, tau)
    # low band: reflect at the window ends (continuous) and interpolate linearly
    p = np.mod(tl, 2 * (n - 1))
    p = np.where(p > n - 1, 2 * (n - 1) - p, p)
    i0 = np.clip(np.floor(p).astype(np.int64), 0, n - 2)
    fr = p - i0
    ls = np.take_along_axis(low, i0, 1) * (1 - fr) + np.take_along_axis(low, i0 + 1, 1) * fr

    tilt = r ** (KAPPA_TILT * freqs / 10000.0)
    hs = np.fft.irfft(np.fft.rfft(hs, axis=1) * tilt, n, axis=1)
    y = (r ** ALPHA_LOW) * ls + (r ** ALPHA_HIGH) * hs
    sig_n = math.sqrt(NOISE_PSD * FS / 2.0)
    y += sig_n * math.sqrt(max(0.0, 1.0 - r ** (2 * ALPHA_HIGH))) * noise
    return (y + dc).astype(np.float32)
