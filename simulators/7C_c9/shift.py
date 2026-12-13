"""Physics-based working-condition simulator for PU bearing windows (see NOTES.md)."""
import math
import zlib
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

FS = 64000.0
N = 3200
# ---- constants ("exponents" of the condition laws and spread of the unknown transfer-path changes) ----
SPEED_HZ = (0.0, 700.0, 1500.0)   # mechanical amplitude ~ rpm^p(f) (fitted: load9 vs load8, above-floor spectra)
SPEED_EXP = (0.3, 1.1, 1.75)
FORCE_EXP = (-0.1, 0.8)    # mechanical amplitude ~ force^b, b uniform in this range per window
HERTZ_EXP = 1.0 / 6.0      # contact-stiffness-controlled resonance ~ force^(1/6) (k ~ F^(1/3))
FLOOR_HZ = 16000.0         # above this only sensor noise is left
SIG_DB = dict(force=3.2, speed=2.4, torque=1.0, base=0.3)   # band-gain spread, dB (per |ln ratio| unit below)
UNIT = dict(force=0.92, speed=0.51, torque=1.95)            # |ln ratio| of the reference changes
KNOT_HZ = 700.0            # correlation length of the random transfer-path gain
CLIP_DB = 14.0
SPIKE_SOS = butter(6, 14000, "high", fs=FS, output="sos")   # no mechanical energy up there
_d = np.zeros(257)
_d[128] = 1.0
SPIKE_IR = sosfiltfilt(SPIKE_SOS, _d)[128 - 24:128 + 25]     # what one single-sample spike looks like after it


def _split_spikes(x):
    """CLEAN-style separation of the single-sample electrical spikes (inverter / EDM) from the mechanical signal."""
    h = np.pad(sosfiltfilt(SPIKE_SOS, x), 24)
    thr = 4.5 * np.median(np.abs(h)) / 0.6745
    sp = np.zeros(len(h))
    win = np.arange(49) - 24
    for _ in range(250):
        p = 24 + int(np.argmax(np.abs(h[24:-24])))
        if abs(h[p]) < thr:
            break
        a = h[p] / SPIKE_IR[24]
        sp[p] += a
        h[p + win] -= a * SPIKE_IR
    return sp[24:-24]


def _envelope(x, w):
    return np.sqrt(uniform_filter1d(x * x, w, mode="nearest") + 1e-12)


def _extend(x, n, rng):
    """Continue a window to n samples by looping at the lag where its impact envelope repeats."""
    if n <= len(x):
        a = int(rng.integers(0, len(x) - n + 1))
        return x[a:a + n]
    e = _envelope(x, 64)
    e = np.minimum(e, 4 * np.median(e))
    e = e - e.mean()
    lags = np.arange(len(x) // 2, len(x) - 400, 16)
    r = [np.dot(e[:-L], e[L:]) / math.sqrt(np.dot(e[:-L], e[:-L]) * np.dot(e[L:], e[L:]) + 1e-12) for L in lags]
    L = int(lags[int(np.argmax(r))])
    f = min(96, len(x) - L)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(f) + 0.5) / f)
    y = np.array(x[:L + f])
    while len(y) < n + 1:
        t = np.array(x[:L + f])
        m = y[-f:] * np.sqrt(1 - ramp) + t[:f] * np.sqrt(ramp)
        y = np.concatenate([y[:-f], m, t[f:]])
    return y[:n]


def _retime(x, s, rng):
    """Change every repetition rate by s (= rpm_to / rpm_from) with resonances and impact shapes untouched:
    grains are laid down at original speed at the impacts, the quiet intervals are shortened / lengthened."""
    src = _extend(x, int(round(N * s)), rng)
    n = len(src)
    e = gaussian_filter1d(np.log(_envelope(src, 96)), 48)
    rank = np.argsort(np.argsort(e)) / max(n - 1, 1)
    g = 2.0 * (1.0 - rank)                                   # mean one, zero at the strongest impact
    slow = np.maximum(1.0 + (1.0 / s - 1.0) * g, 0.12)
    tmap = np.cumsum(slow)
    tmap *= N / tmap[-1]
    H, G = 128, 256
    win = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(G) + 0.5) / G)
    pad = np.concatenate([src[G:0:-1], src, src[-2:-2 * G - 2:-1]])
    out, nrm = np.zeros(N + 2 * G), np.zeros(N + 2 * G)
    prev = None
    for k in range(N // H + 2):
        tau = np.interp((k - 0.5) * H + H / 2, tmap, np.arange(n))
        p = int(round(tau))                                  # grain centre in src; grain start = p-H+G in pad
        p = min(max(p - H + G, 0), len(pad) - 3 * H - 2)
        if prev is not None and prev + H + G <= len(pad) and abs(p - prev - H) > 4:
            tgt = pad[prev + H:prev + H + H]                 # natural continuation of the last grain
            d = np.arange(max(p - 40, 0), min(p + 41, len(pad) - G))
            seg = np.lib.stride_tricks.sliding_window_view(pad, H)[d]
            c = seg @ tgt / np.sqrt((seg * seg).sum(1) + 1e-9)
            p = int(d[int(np.argmax(c))])
        elif prev is not None:
            p = min(prev + H, len(pad) - G)
        prev = p
        out[k * H:k * H + G] += win * pad[p:p + G]
        nrm[k * H:k * H + G] += win
    return (out / np.maximum(nrm, 1e-3))[H:H + N]


def _one(x, fc, tc, rng):
    s = tc["rpm"] / fc["rpm"]
    fr = tc["force_n"] / fc["force_n"]
    tr = tc["torque_nm"] / max(fc["torque_nm"], 1e-6)
    us, uf, ut = (abs(math.log(max(v, 1e-6))) / UNIT[k] for k, v in (("speed", s), ("force", fr), ("torque", tr)))
    dc = float(x.mean())
    white = float(np.mean(np.abs(np.fft.rfft(x - dc)[np.fft.rfftfreq(N, 1 / FS) > FLOOR_HZ]) ** 2))   # floor + spikes
    sp = _split_spikes(x)
    y = x - sp
    y -= y.mean()
    if abs(s - 1) > 1e-6:
        y = _retime(y, s, rng)
        sp = np.roll(sp, int(rng.integers(0, N)))            # spikes are not shaft-synchronous: rate kept

    # --- impact-vs-background dynamics: unloaded race sectors, shorter load zone, slip --------------------
    amt = uf + 0.5 * us
    if amt > 0:
        e = gaussian_filter1d(_envelope(y, 64), 32)
        e = e / np.exp(np.mean(np.log(e)))
        gam = 0.18 * min(amt, 1.5) * rng.normal() - 0.25 * min(max(math.log(s), -1.0), 1.0)
        f_r = tc["rpm"] / 60.0
        depth = 0.25 * min(uf, 1.5) * rng.uniform()          # load-zone modulation at shaft rate
        am = 1 + depth * np.cos(2 * np.pi * f_r * np.arange(N) / FS + rng.uniform(0, 2 * np.pi))
        y = y * np.clip(e ** gam, 0.4, 2.5) * am

    # --- spectrum: sensor floor fixed, mechanical part scaled + resonances moved ---------------------------
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(N, 1 / FS)
    P = gaussian_filter1d(np.abs(Y) ** 2, 4) + 1e-12         # ~ 190 Hz FWHM
    hf = f > FLOOR_HZ
    floor = min(float(np.mean(np.abs(Y[hf]) ** 2)), float(np.mean(P)))
    M = np.maximum(P - (0.9 * white if s > 1 else floor), 0.03 * P)   # mechanical spectrum
    lnM = gaussian_filter1d(np.log(M), 2)
    # resonance shift: the contact-controlled share of each mode's stiffness is drawn smoothly over frequency
    q = gaussian_filter1d(rng.normal(size=len(f) + 800), 2500 / 20.0)[400:-400]
    q = q / 0.0475                                    # unit variance for this smoothing length
    share = np.clip(rng.uniform(0, 0.5) + 0.2 * q, -0.1, 1.0)
    alpha = fr ** (HERTZ_EXP * share)
    lnW = np.interp(f / alpha, f, lnM)
    # gains
    b = rng.uniform(*FORCE_EXP)
    amp = s ** np.interp(f, SPEED_HZ, SPEED_EXP) * fr ** b
    z = gaussian_filter1d(rng.normal(size=len(f) + 400), KNOT_HZ / 20.0)[200:-200]
    z = z * math.sqrt(2 * math.sqrt(math.pi) * KNOT_HZ / 20.0)
    sig = math.sqrt(SIG_DB["base"] ** 2 + sum((SIG_DB[k] * u) ** 2 for k, u in (("force", uf), ("speed", us), ("torque", ut))))
    sig = min(sig, 4.0)
    gdb = sig * z + 0.5 * sig * rng.normal() * (f - 5000) / 5000 * (f < 1.2e4)   # local + tilt
    T = np.exp(lnW) * amp ** 2 * 10 ** (gdb / 10)            # target mechanical spectrum
    lim = 10 ** (CLIP_DB / 10) * np.maximum(amp ** 2, 1.0)
    h2 = np.clip(T / M, amp ** 2 / 10 ** (CLIP_DB / 10), lim)
    snr = M / P                                              # Wiener split of the window
    up = h2 > 1
    H2 = np.where(up, h2 * snr + (1 - snr), h2)              # boost only the mechanical share
    miss = np.where(up, 0.0, (1 - h2)) * np.minimum(floor, P)   # floor removed by attenuation, put back
    W = np.fft.rfft(rng.normal(size=N)) / math.sqrt(N)
    Z = Y * np.sqrt(H2) + W * np.sqrt(miss)
    Z[0] = 0
    y = np.fft.irfft(Z, N) + sp
    return y - y.mean() + dc


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    out = np.empty((len(X), N), dtype=np.float32)
    for i, x in enumerate(X):
        rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(x.tobytes())])
        out[i] = _one(x.astype(np.float64), from_cond, to_cond, rng)
    return np.nan_to_num(out)
