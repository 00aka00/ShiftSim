"""Physics simulator of a working-condition change (PU bearing rig). See NOTES.md."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import get_window

FS, NW, HOP = 64000.0, 128, 32
WIN = get_window("hann", NW, fftbins=True)
FR = np.fft.rfftfreq(NW, 1 / FS)
N_EXP, N_LOW = 2.0, 0.8              # vibration amplitude ~ rpm^N_EXP above 1 kHz, ~ rpm^N_LOW below (fitted 900/1500 rpm)
A_LO, A_HI = -0.2, 1.0               # force law of the mechanical amplitude ~ F^a, a ~ U(A_LO, A_HI) (unknown, randomised)
HERTZ = 1.0 / 6.0                    # contact stiffness ~ F^(1/3)  ->  contact-mode frequency ~ F^(1/6)
EQ_BASE, EQ_F, EQ_T, EQ_R = 0.7, 3.5, 0.4, 2.0   # dB std of random modal gains: remounting, per |ln| force / torque / speed
BETA = 0.2                           # impact-sharpness exponent std per |ln force|


def _rng(x, seed):
    b = np.frombuffer(x.tobytes(), dtype=np.uint32).astype(np.uint64)
    h = int((b * (2 * np.arange(b.size, dtype=np.uint64) + np.uint64(1))).sum() & np.uint64(0x7FFFFFFF))
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, h])


def _split(x, g, rng):
    """x = mechanical + electrical. The electrical part is white (flat to 32 kHz), bursts are 50-Hz locked, and it is
    independent of speed/load; its instantaneous level is read off above the mechanical band (15-30 kHz). Noise hidden
    under mechanical bins will be scaled by g with them; for g < 1 the missing part is topped up."""
    p = NW
    y = np.pad(x, p, mode="reflect")
    nf = (y.size - NW) // HOP + 1
    idx = np.arange(NW)[None] + HOP * np.arange(nf)[:, None]
    S = np.fft.rfft(y[idx] * WIN, axis=1)
    P = np.abs(S) ** 2
    Nl = P[:, (FR > 15000) & (FR < 30000)].mean(1)
    Nl = np.convolve(Nl, [0.25, 0.5, 0.25], mode="same")[:, None]
    Ps = uniform_filter1d(uniform_filter1d(P, 3, axis=1, mode="nearest"), 3, axis=0, mode="nearest")
    M = np.maximum(1.0 - (1.5 if g < 1 else 1.1) * Nl / (Ps + 1e-20), 0.0) * (FR < 14000)
    nrm = np.zeros(y.size)
    np.add.at(nrm, idx, np.broadcast_to(WIN ** 2, idx.shape))

    def synth(Z):
        out = np.zeros(y.size)
        np.add.at(out, idx, np.fft.irfft(Z, n=NW, axis=1) * WIN)
        return (out / np.maximum(nrm, 1e-6))[p:-p]

    m = synth(S * M)
    e = x - m
    if g < 1:
        W = np.fft.rfft(rng.standard_normal(y.size)[idx] * WIN, axis=1) / math.sqrt((WIN ** 2).sum())
        Nl = np.minimum(Nl, Ps)
        e = e + synth(W * np.sqrt(np.maximum(Nl * (1 - g * g) - Ps * (1 - M) ** 2, 0.0)))
    return m, e


def _timescale(m, r, rng):
    """Impact/modulation rates times r with resonances untouched: aligned overlap-add of grains read r times faster;
    read position folds at the window ends."""
    n, hs, L, sr = m.size, 128, 256, 24
    pad = L + sr
    y = np.pad(m, pad, mode="reflect")
    w = np.sin(np.pi * (np.arange(L) + 0.5) / L) ** 2
    out, nrm = np.zeros(n + 2 * L), np.zeros(n + 2 * L)
    u0 = rng.uniform(0, n * (1 - r)) if r < 1 else 0.0
    prev = None
    for j in range((n + L) // hs + 1):
        u = abs(u0 + (j - 1) * hs * r) % (2 * n)
        c = int(round(2 * n - u if u > n else u)) - L // 2 + pad
        if prev is not None:
            nat = y[prev + hs:prev + hs + L - hs] if prev + L <= y.size else None
            if nat is not None:
                lo = max(c - sr, 0)
                hi = min(c + sr, y.size - L)
                if hi >= lo:
                    cc = np.correlate(y[lo:hi + L - hs], nat, mode="valid")
                    c = lo + int(np.argmax(cc[:hi - lo + 1]))
        c = min(max(c, 0), y.size - L)
        out[j * hs:j * hs + L] += w * y[c:c + L]
        nrm[j * hs:j * hs + L] += w
        prev = c
    o = out[L:L + n] / np.maximum(nrm[L:L + n], 1e-3)
    return o


def _one(x, fc, tc, seed):
    rng = _rng(x, seed)
    x = x.astype(np.float64)
    mu = x.mean()
    r = tc["rpm"] / fc["rpm"]
    sr, sf = math.log(r), math.log(tc["force_n"] / fc["force_n"])
    st = math.log(tc["torque_nm"] / fc["torque_nm"])
    ga = rng.uniform(A_LO, A_HI) * sf            # log gain from the force; speed part below
    m, e = _split(x - mu, math.exp(ga + N_EXP * sr), rng)   # electrical part e and sensor offset mu do not see the condition
    if abs(sr) > 0.02:
        m = _timescale(m, r, rng)
    n = m.size
    if sf:                                      # load zone / impact sharpness change
        env = np.sqrt(gaussian_filter1d(m * m, 48, mode="reflect")) + 1e-9
        ref = np.sqrt((m * m).mean()) + 1e-9
        m = m * np.clip(env / ref, 0.2, 5.0) ** (BETA * sf * rng.standard_normal())
    M = np.fft.rfft(m)
    f = np.fft.rfftfreq(n, 1 / FS)
    E = gaussian_filter1d(np.abs(M) ** 2, 7, mode="nearest") + 1e-12
    # resonances: contact-controlled (low) modes follow the Hertzian stiffness, structural modes stay
    u = rng.uniform(0, 1) * np.exp(-f / rng.uniform(2500, 9000))
    s = np.exp(HERTZ * sf * u + 0.004 * rng.standard_normal())
    lg = 0.5 * np.log(np.interp(f / s, f, E) / E)
    # modal gains: smooth random equaliser, ~1 kHz wide
    sd = math.sqrt(EQ_BASE ** 2 + (EQ_F * sf) ** 2 + (EQ_T * st) ** 2 + (EQ_R * sr) ** 2)
    knots = np.arange(0, 33000, 900)
    eq = np.interp(f, knots, sd * rng.standard_normal(knots.size))
    lo = 1.0 / (1.0 + np.exp((f - 900) / 100))
    g = ga + (N_LOW * lo + N_EXP * (1 - lo)) * sr
    H = np.exp(np.clip(lg, -1.5, 1.5) + g + eq * math.log(10) / 20)
    y = np.fft.irfft(M * H, n=n) + e + mu
    return y


def transform(X, from_cond, to_cond, seed):
    X = np.ascontiguousarray(X, dtype=np.float32)
    return np.stack([_one(x, from_cond, to_cond, seed) for x in X]).astype(np.float32)
