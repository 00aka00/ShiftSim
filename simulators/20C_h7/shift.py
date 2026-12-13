"""Physics simulator of a shaft-speed (working-condition) change for HUST bearing vibration windows.

Source-filter view of an accelerometer window:
    x(t) = [speed-locked excitation e(t)]  *  [fixed structural transmission path h]  +  noise
- Excitation (bearing impacts at BPFO/BPFI/BSF, inner-race AM at f_r, ball AM at the cage rate, shaft
  harmonics 1x, 2x, ...) is locked to shaft angle -> every rate / line spacing scales with a = f_to / f_from.
- Structural resonances (~1.9-2.3 kHz, 3.3 kHz, 4.5 kHz) do NOT move with speed.

Implementation = a frequency map s(f) (output frequency f <- source frequency s) applied to the DTFT of a
segment of a*N source samples, which is equivalent to stretching that segment to N output samples:
- low band (< F_X, shaft orders / fault-rate harmonics): s = f / a          (plain re-timing, everything moves)
- resonance band: frequency axis cut into bands of width W; inside a band s = c + (f - c) / a, i.e. the band's
  complex envelope is re-timed (impact train / modulation spacing scales) while its carrier c stays put
  (resonances fixed).  The band grid gets a random offset per window so seams do not sit at fixed frequencies.
- speed-dependent gains: amplitude ~ speed^Q (steep for low shaft orders, mild for the resonance band),
  exponents fitted to the 70/75/80 Hz source recordings (median over classes of log-power slopes).
"""
import math
import numpy as np

FS = 25600.0
Q_LO = 6.0        # amplitude exponent vs speed, low shaft orders (fitted: median log-power slope ~12)
Q_HI = 2.0        # amplitude exponent vs speed, resonance band   (fitted power slope ~4)
F_X = 1000.0      # crossover (Hz) between speed-locked low band and fixed-resonance band
W_BAND = 1000.0   # width (Hz) of the carrier-preserving bands
JITTER = 0.003    # +-0.3 % random speed jitter (speed-controller fluctuation)
PAD = 8           # DTFT zero-padding factor (bin spacing FS / (PAD*N))
CHUNK = 256
MARGIN = 256     # extra output samples on each side (absorb edge effects, then cropped)
TAPER = 128


def _shaft_hz(c):
    if c.get("rpm") is not None:
        return float(c["rpm"]) / 60.0
    return 0.99 * float(c["set_hz"])


def _window_rng(x, seed):
    h = int(np.abs(x[::7].astype(np.float64)).sum() * 1e4) % 2147483647
    return np.random.default_rng([int(seed) % 2147483647, h])


def _source_freq(f, a, off):
    """Map output frequencies f (Hz) to source frequencies, for one window (stretch a, band-grid offset)."""
    s = f / a
    hi = f >= F_X
    k = np.floor((f[hi] - F_X - off) / W_BAND)
    c = F_X + off + (k + 0.5) * W_BAND
    s_hi = c + (f[hi] - c) / a
    s[hi] = s_hi                                       # first band may start below F_X (random grid offset)
    return np.clip(s, 0.0, FS / 2.0)


def _log_gain(f, f1, a_nom):
    o = f / f1
    w = np.clip((16.0 - o) / 8.0, 0.0, 1.0)            # 1 below 8 orders, 0 above 16 orders
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return (Q_HI + (Q_LO - Q_HI) * w) * math.log(a_nom)


def _transform_chunk(X, f0, f1, seed):
    n, N = X.shape
    a_nom = f1 / f0
    mu = X.mean(1, keepdims=True)
    x0 = X - mu
    No = N + 2 * MARGIN                                    # work on a longer output, crop the middle N
    L = PAD * No
    f = np.fft.rfftfreq(No, 1.0 / FS)
    out_spec = np.empty((n, f.size), dtype=np.complex128)
    ext = np.concatenate([x0[:, ::-1], x0, x0[:, ::-1]], axis=1)   # mirror extension, data at [N, 2N)
    for i in range(n):
        r = _window_rng(X[i], seed)
        a = a_nom * (1.0 + JITTER * (2.0 * r.random() - 1.0))
        M = int(round(a * N))
        Mt = int(round(a * No))
        t0 = int(r.random() * max(N - M, 0)) if M <= N else -int(r.random() * min(M - N, N))
        st = N + t0 - (Mt - M) // 2
        seg = ext[i, st:st + Mt] * _taper(Mt)
        S = np.fft.rfft(seg, L)                              # DTFT of the segment on a fine grid
        s = _source_freq(f, a, r.random() * W_BAND)
        u = s / FS * L
        j = np.minimum(np.floor(u).astype(np.int64), S.size - 2)
        t = u - j
        out_spec[i] = ((1.0 - t) * S[j] + t * S[j + 1]) * (No / Mt)
    g = np.exp(_log_gain(f, f1, a_nom))
    y = np.fft.irfft(out_spec * g[None, :], n=No, axis=1)[:, MARGIN:MARGIN + N]
    return y + mu


def _taper(m):
    w = np.ones(m)
    k = min(TAPER, m // 2)
    w[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    w[m - k:] = w[:k][::-1]
    return w


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    f0, f1 = _shaft_hz(from_cond), _shaft_hz(to_cond)
    out = [_transform_chunk(X[i:i + CHUNK], f0, f1, seed) for i in range(0, len(X), CHUNK)]
    return np.concatenate(out).astype(np.float32)
