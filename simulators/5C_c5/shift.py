"""Source-filter simulator of a working-condition change for PU bearing vibration (see NOTES.md)."""
import math
import zlib
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter

FS = 64000.0
# dB change of the vibration spectrum when the radial force goes 400 -> 1000 N (median over classes, sources 7 -> 8):
# contact stiffening moves the structural modes up (3.1->3.4, 5.6->5.9, 7.8 kHz ...). Frequencies in kHz.
F_KHZ = (0.0, 0.45, 0.75, 1.1, 1.4, 1.9, 2.3, 2.65, 3.1, 3.3, 3.5, 3.75, 4.1, 5.0, 5.5, 5.9, 6.15, 6.6, 7.2, 7.75, 8.1, 8.6, 9.1, 10.0, 11.0, 12.0)
F_DB = (0.0, 0.3, 1.9, 2.9, 2.6, 1.6, -0.6, -3.8, -3.1, 2.8, 3.5, 1.9, 1.0, 0.0, -1.0, 3.8, 4.2, 1.8, 0.9, 4.6, 4.0, 1.0, -1.4, -1.0, -1.5, 0.0)

NW, HOP, HF = 64, 16, 15            # 1 ms frames; bins >= 15 kHz hold only the electrical noise floor
ORDER = 160                         # AR model of the structural transmission path
GRAIN = 48                          # grain hop of the time-scale change (0.75 ms)


def _split(x, rng, retimed):
    """x = v + e: vibration v (<14 kHz) and white-spectrum, bursty electrical interference e (local Wiener filter)."""
    n = len(x)
    pad = np.pad(x, NW, mode="reflect")
    nf = (len(pad) - NW) // HOP + 1
    idx = np.arange(NW)[None, :] + HOP * np.arange(nf)[:, None]
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * math.pi * np.arange(NW) / NW))
    S = np.fft.rfft(pad[idx] * win, axis=1)
    P = np.abs(S) ** 2
    N = P[:, HF:NW // 2].mean(1, keepdims=True) + 1e-12
    Ps = uniform_filter1d(P, 3, axis=0) + 1e-12
    G = np.clip(1.0 - N / Ps, 0.0, 1.0)
    G[:, HF - 1:] = 0.0
    X = np.fft.rfft(pad)
    X[: len(X) * HF * 2 // NW] = 0.0                    # > 15 kHz: interference only -> its sample-level envelope
    env = np.sqrt(uniform_filter1d(np.fft.irfft(X, len(pad)) ** 2, 5) * NW / (NW - 2.0 * HF))
    M = np.fft.rfft((env * rng.standard_normal(len(pad)))[idx] * win, axis=1)
    fill = M * np.sqrt(1.0 - (1.0 - G) ** 2)

    def synth(Z):
        fr = np.fft.irfft(Z, NW, axis=1) * win
        out = np.zeros(len(pad))
        for s in range(NW // HOP):
            blk = fr[s::NW // HOP]
            out[s * HOP: s * HOP + blk.size] += blk.ravel()
        return out[NW: NW + n] * 2.0 * HOP / NW
    if not retimed:                                     # same speed: exact complementary split, v + e = x
        return synth(S * G), synth(S * (1.0 - G))
    return synth(S * G ** 0.7), synth(S * (1.0 - G) + fill)


def _retime(r, v, ratio, rng):
    """Play the excitation r at shaft-speed ratio = to/from rpm: impacts keep their shape (rate 1), their spacing scales
    by 1/ratio because the lulls between them are stretched / compressed (monotone time map + overlap-add grains)."""
    n = len(r)
    need = int(math.ceil(n * ratio)) + 4 * GRAIN
    if need > n:                                        # faster target: continue with another part of the window
        rolls = [int(rng.integers(n)) for _ in range(need // n + 1)]
        src, ref = [np.concatenate([np.roll(q, -k) for k in rolls]) for q in (r, v)]
    else:
        src, ref = r, v
    m = len(src)
    env = np.sqrt(uniform_filter1d(src * src, 2 * GRAIN, mode="nearest"))
    med = np.median(env) + 1e-12
    w = np.clip((env / med - 1.5) / 1.5, 0.0, 1.0)      # 1 inside impacts, 0 in lulls
    w = uniform_filter1d(w, GRAIN, mode="nearest")
    w *= min(1.0, 0.5 / (w.mean() + 1e-9))
    slow = 1.0 + (1.0 / ratio - 1.0) * (1.0 - w) / (1.0 - w).mean()
    u = np.concatenate([[0.0], np.cumsum(np.maximum(slow, 0.05))])    # output time of each source sample
    start = rng.random() * max(u[-1] - n - GRAIN, 0.0)
    cent = np.arange(0, n + 2 * GRAIN, GRAIN)
    tau = np.interp(cent + start, u, np.arange(len(u)))
    ramp = 0.5 - 0.5 * np.cos(math.pi * (np.arange(GRAIN) + 0.5) / GRAIN)
    out = np.zeros(len(cent) * GRAIN)
    prev = None
    for c, t in zip(cent, tau):                         # WSOLA: hold the lag, then jump to the best aligned position
        lag = float(t) - c
        if prev is None:
            prev = int(round(lag))
        pa = np.clip(np.arange(c, c + GRAIN) + prev, 0, m - 1)
        y = src[pa]
        if abs(lag - prev) >= GRAIN / 2:
            lo = int(np.clip(c + int(round(lag)) - GRAIN, 0, m - 4 * GRAIN))
            wide = np.clip(np.arange(c - GRAIN // 2, c + 3 * GRAIN // 2) + prev, 0, m - 1)
            cand = np.lib.stride_tricks.sliding_window_view(ref[lo: lo + 4 * GRAIN], 2 * GRAIN)
            cc = cand @ ref[wide] / np.sqrt((cand ** 2).sum(1) + 1e-12)
            new = lo + int(np.argmax(cc)) + GRAIN // 2 - int(c)
            if new != prev:
                b = src[np.clip(np.arange(c, c + GRAIN) + new, 0, m - 1)]
                rho = float(np.clip((y @ b) / (math.sqrt((y @ y) * (b @ b)) + 1e-12), 0.0, 1.0))
                y = ((1.0 - ramp) * y + ramp * b) / np.sqrt(ramp ** 2 + (1.0 - ramp) ** 2 + 2.0 * rho * ramp * (1.0 - ramp))
                prev = new
        out[c: c + GRAIN] = y
    return out[:n]


def _one(x, fc, tc, seed):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(np.asarray(x, dtype=np.float32).tobytes())])
    n, mean = len(x), x.mean()
    x = x - mean
    ratio = float(tc["rpm"]) / float(fc["rpm"])
    lf = math.log(float(tc["force_n"]) / float(fc["force_n"])) / math.log(2.5)
    v, e = _split(x, rng, abs(ratio - 1.0) > 1e-3)
    # 1. speed: source-filter model, excitation re-timed in shaft angle, transmission path (AR poles) unchanged
    if abs(ratio - 1.0) > 1e-3:
        V = np.abs(np.fft.rfft(v, 2 * n)) ** 2
        ac = np.fft.irfft(V)[: ORDER + 1]
        ac *= np.exp(-0.5 * (2 * math.pi * 12.0 * np.arange(ORDER + 1) / FS) ** 2)
        ac[0] = ac[0] * 1.0005 + 1e-9
        a = np.concatenate([[1.0], -solve_toeplitz(ac[:-1], ac[1:])])
        rms = math.sqrt(np.mean(v * v)) + 1e-12
        z = lfilter([1.0], a, np.concatenate([np.zeros(n), _retime(lfilter(a, [1.0], v), v, ratio, rng)]))[n:]
        z2 = math.sqrt(np.mean(z * z)) + 1e-12
        v = z * float(np.clip(rms / z2, 0.7, 1.4))
    # 2. amplitudes: impact / rolling-noise strength ~ speed^p (p uncertain), force moves the modes, random mode gains
    f = np.fft.rfftfreq(n, 1.0 / FS) / 1000.0
    octv = np.clip(np.log2(np.maximum(f, 0.1) / 3.0), -2.0, 2.0)
    p = rng.uniform(0.8, 1.6) + rng.uniform(-0.15, 0.25) * octv
    act = min(1.0, abs(math.log(ratio)) / 0.5 + 0.5 * abs(lf))
    knots = rng.standard_normal(16) * 1.5 * act
    db = 20.0 * p * math.log10(ratio) + lf * np.interp(f, F_KHZ, F_DB) + np.interp(f, np.arange(16), knots)
    v = np.fft.irfft(np.fft.rfft(v) * 10.0 ** (db / 20.0), n)
    # 3. electrical interference: not of mechanical origin, keeps its level and timing
    e = e * (1.0 + 0.1 * act * rng.standard_normal())
    return v + e + mean


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    return np.stack([_one(x, from_cond, to_cond, seed) for x in X]).astype(np.float32)
