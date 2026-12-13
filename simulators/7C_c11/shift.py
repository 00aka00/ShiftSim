"""Simulator of a working-condition change (speed, torque, radial force) for bearing vibration.

x = DC + mechanical part (impacts filtered by structural modes) + additive sensor/EMI floor (condition-independent).
Only the mechanical part is changed; the floor keeps its absolute level.  See NOTES.md.
"""
import math, zlib
import numpy as np
from scipy.fft import rfft, irfft, ifft, rfftfreq

FS = 64000.0
N = 3200
# mode bands (Hz): edges sit in the valleys of the source spectra, centres on the structural modes
EDGES = [0.0, 450.0, 1000.0, 2300.0, 4700.0, 7000.0, 8800.0, 13000.0]
CENTRES = [100.0, 650.0, 1350.0, 3400.0, 5900.0, 7850.0, 9900.0]
SPEED_EXP = [1.2, 1.2, 1.9, 2.1, 2.0, 2.0, 2.5]       # mechanical amplitude ~ rpm^p (fitted 900 <-> 1500 rpm)
KNOTS = [0.0, 300.0, 700.0, 1200.0, 1800.0, 2600.0, 3400.0, 4600.0, 5900.0, 7000.0, 7850.0, 8800.0, 9900.0, 11500.0, 13500.0]
NF, HOP = 256, 64                                     # STFT for the mechanical / floor split
SPLIT_LO, SPLIT_HI = 16000.0, 30000.0                 # only floor here
LOG_DB = 20.0 / math.log(10.0)

PAR = dict(force_exp=(-0.2, 0.8),    # amplitude ~ F^a, a ~ U(.)
           force_db=4.0,             # sd of the per-knot transmission change, dB per unit |ln F ratio|
           torque_db=0.5,            # same for torque
           speed_db=2.0,             # same for speed
           contact=0.20,             # max participation of Hertz contact stiffness (f ~ F^(1/6)) in a mode
           detune=0.006,             # sd of random mode detuning per unit condition change
           sharp=0.35)               # sd of envelope exponent change per unit |ln F ratio|


def _smooth(P):
    Q = np.pad(P, ((0, 0), (1, 1), (1, 1)), mode="edge")
    Q = (Q[:, :-2] + Q[:, 1:-1] + Q[:, 2:]) / 3.0
    return (Q[:, :, :-2] + Q[:, :, 1:-1] + Q[:, :, 2:]) / 3.0


def _split(x, noise):
    """Wiener split; the returned floor has the floor's own (time-varying, white) level at all frequencies."""
    pad = NF
    win = np.sin(math.pi * (np.arange(NF) + 0.5) / NF)
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    np_ = np.pad(noise, ((0, 0), (pad, pad)), mode="wrap")
    nfr = (xp.shape[1] - NF) // HOP + 1
    idx = np.arange(NF)[None] + HOP * np.arange(nfr)[:, None]
    A = rfft(xp[:, idx] * win, axis=2)
    Z = rfft(np_[:, idx] * win, axis=2)
    P = _smooth(np.abs(A) ** 2)
    f = rfftfreq(NF, 1.0 / FS)
    hf = (f >= SPLIT_LO) & (f <= SPLIT_HI)
    Nt = P[:, :, hf].mean(2, keepdims=True)
    W = np.clip(1.0 - Nt / np.maximum(P, 1e-20), 0.0, 1.0)
    W = np.where(f >= EDGES[-1], 0.0, W)
    Zn = Z * np.sqrt(Nt / (win ** 2).sum())
    R = (1.0 - W) * A + np.sqrt(1.0 - (1.0 - W) ** 2) * Zn
    norm = np.zeros(xp.shape[1])
    for i in range(nfr):
        norm[idx[i]] += win ** 2

    def back(Y):
        y = irfft(Y, NF, axis=2) * win
        o = np.zeros_like(xp)
        for i in range(nfr):
            o[:, idx[i]] += y[:, i]
        return (o / np.maximum(norm, 1e-9))[:, pad:pad + N]
    return back(W * A), back(R)


def _loop_lag(env, lo, hi):
    """Lag (samples) with the best envelope self-similarity: where a too-short record is spliced on itself."""
    e = env - env.mean()
    ac = irfft(np.abs(rfft(e, 2 * N)) ** 2, 2 * N)[:N]
    ac = ac / (N - np.arange(N))
    return lo + int(np.argmax(ac[lo:hi]))


def _take(B, tau):
    i = np.clip(tau.astype(np.int64), 0, N - 2)
    w = np.clip(tau - i, 0.0, 1.0)
    return B[i] * (1.0 - w) + B[i + 1] * w


def _one(x, rng, s):
    """One mechanical record (n) -> changed condition."""
    r = s["r"]
    M = rfft(x)
    f = rfftfreq(N, 1.0 / FS)
    t = np.arange(N)
    # --- gain of the mechanical part: force law + speed law + random smooth transmission change
    a = rng.uniform(*PAR["force_exp"])
    g0 = a * s["lf"]
    sd = math.sqrt((PAR["force_db"] * s["lf"]) ** 2 + (PAR["torque_db"] * s["lt"]) ** 2 + (PAR["speed_db"] * s["lr"]) ** 2)
    kn = rng.standard_normal(len(KNOTS)) * sd / LOG_DB
    M = M * np.exp(g0 + np.interp(f, KNOTS, kn))
    # --- kinematic time axis for the new speed
    if r != 1.0:
        if r < 1.0:
            u = r * t + rng.uniform() * (1.0 - r) * (N - 1)
            lag, m = N, 1
        else:
            e = np.abs(ifft(np.where(f >= 1000.0, M, 0.0) * 2.0, N))
            e = np.convolve(e, np.ones(65) / 65.0, mode="same")
            lag, m = _loop_lag(e, 600, 2600), 96
            u = r * t
        k = np.maximum(np.ceil((u - (N - 1)) / lag), 0.0)
        tau = u - k * lag
        fade = np.clip((tau - (N - 1 - m)) / m, 0.0, 1.0) if r > 1.0 else None
    out = np.zeros(N)
    amt = abs(s["lf"]) + abs(s["lr"]) + 0.25 * abs(s["lt"])
    for b in range(len(CENTRES)):
        lo, hi, fc = EDGES[b], EDGES[b + 1], CENTRES[b]
        H = np.sqrt(np.clip((f - lo) / 150.0 + 0.5, 0.0, 1.0)) if b else 1.0
        H = H * np.sqrt(np.clip((hi - f) / 150.0 + 0.5, 0.0, 1.0))
        full = np.zeros(N, dtype=complex)
        full[:len(f)] = M * H ** 2 * 2.0
        full[0] *= 0.5
        z = ifft(full)
        # mode shift: contact-stiffness participation + small random detuning (not for the kinematic band)
        eps = 0.0
        if b >= 2:
            eps = rng.uniform(0.0, PAR["contact"]) * s["lf"] / 6.0 + rng.standard_normal() * PAR["detune"] * amt
        if r != 1.0:
            if b == 0:       # kinematic band: entry/exit waveform is fixed in shaft angle -> resample baseband
                z = z * np.exp(-2j * math.pi * fc * t / FS)
            else:            # structural bands: keep the ringing (carrier), move only the impact envelope
                q = np.abs(z)
                q = np.sqrt(np.convolve(np.pad(q * q, 48, mode="reflect"), np.ones(97) / 97.0, mode="valid"))
                q = q + 0.25 * math.sqrt(float((q * q).mean())) + 1e-9
                carrier, z = z / q, q
            y = _take(z, tau)
            if fade is not None:
                y = y * (1.0 - fade) + _take(z, np.maximum(tau - lag, 0.0)) * fade
            z = y * np.exp(2j * math.pi * fc * t / FS) if b == 0 else y * carrier
            z = z * r ** SPEED_EXP[b]
        if eps != 0.0:
            z = z * np.exp(2j * math.pi * fc * eps * t / FS)
        out += z.real
    # --- impact contrast: load zone / preload changes impacts relative to the running background
    if s["lf"] != 0.0:
        e = np.sqrt(np.convolve(np.pad(out ** 2, 64, mode="reflect"), np.ones(129) / 129.0, mode="valid"))
        rms = math.sqrt(float((out ** 2).mean())) + 1e-12
        q = np.clip(rng.standard_normal() * PAR["sharp"], -0.6, 0.6) * abs(s["lf"])
        h = np.clip(e / rms, 0.1, 10.0) ** q
        y = out * h
        out = y * rms / (math.sqrt(float((y ** 2).mean())) + 1e-12)
    return out


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64)
    s = dict(r=to_cond["rpm"] / from_cond["rpm"],
             lt=math.log(max(to_cond["torque_nm"], 0.01) / max(from_cond["torque_nm"], 0.01)),
             lf=math.log(max(to_cond["force_n"], 1.0) / max(from_cond["force_n"], 1.0)))
    s["lr"] = math.log(s["r"])
    Y = np.empty(X.shape, dtype=np.float32)
    for j in range(0, len(X), 100):
        C = X[j:j + 100]
        rngs = [np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(c.astype(np.float32).tobytes())]) for c in C]
        dc = C.mean(1, keepdims=True)
        noise = np.stack([g.standard_normal(N) for g in rngs])
        M, R = _split(C - dc, noise)
        for i, g in enumerate(rngs):
            Y[j + i] = _one(M[i], g, s) + R[i] + dc[i, 0]
    return Y
