"""Physics simulator of a working-condition change for PU (6203) bearing vibration windows.

transform(X, from_cond, to_cond, seed) -> (n, 3200) float32

Signal model of one window (64 kHz, 3200 samples):
    x = DC + low(t) + impacts(t) + background(t)
  * DC: sensor offset, unchanged.
  * low  (< ~400 Hz): shaft-synchronous content -> frequencies scale with speed (time-resampled by r).
  * impacts: defect impacts (envelope peaks) each ringing the fixed structural resonances. On a speed
    change r = rpm_to/rpm_from the impact *times* are re-spaced by 1/r (so BPFO/BPFI/FTF/f_r-modulation all
    scale with speed) while each impact waveform (resonance frequency + decay) is kept; impact strength
    scales ~ r^b_imp and the longer defect over-roll at low speed attenuates high frequencies (tilt).
  * background: rolling/structure noise between impacts, re-synthesised for the new duration by random
    power-complementary grains (spectrum preserved), mechanical part scales ~ r^b_bg.
  * electronic noise floor (flat; the chain low-passes mechanics above ~11.5 kHz): estimated per window
    from 13-30 kHz and kept constant (it does not depend on speed or load -- verified on the sources).
  * load: radial force changes the mechanical spectrum by a band curve fitted on load7 vs load8
    (applied in proportion to log force ratio); torque 0.1 -> 0.7 Nm showed no effect (< 0.6 dB) -> ignored.
Randomised (seeded) physical parameters: slip/speed-ratio jitter, speed exponents, tilt corner.
"""
import math
import numpy as np

FS = 64000.0
NW = 3200
# median (over 12 classes) mechanical power change [dB] per 1 kHz band (0..11 kHz) for force 400 N vs 1000 N
FORCE_DB = np.array([-1.4, -2.6, 2.5, -1.5, -0.4, -1.5, -3.1, -3.3, -1.6, 0.1, 1.6, 0.6])
FORCE_REF = math.log(400.0 / 1000.0)
F_LOW = 400.0        # below: shaft-synchronous content, frequency scales with speed
FREQ = np.fft.rfftfreq(NW, 1.0 / FS)


def _smooth(p, k):
    c = np.cumsum(np.concatenate([np.zeros(1), p]))
    h = k // 2
    i = np.arange(len(p))
    lo = np.clip(i - h, 0, len(p)); hi = np.clip(i + h + 1, 0, len(p))
    return (c[hi] - c[lo]) / (hi - lo)


def _floor(X):
    m = (FREQ > 13000) & (FREQ < 30000)
    return np.mean(np.abs(X[m]) ** 2)


def _mech_filter(x, gain_f, N=None):
    """Scale the mechanical (above-floor) part of x by gain_f(f) while keeping the electronic floor."""
    X = np.fft.rfft(x)
    P = _smooth(np.abs(X) ** 2, 15) + 1e-20
    if N is None:
        N = _floor(X)
    Pm = np.maximum(P - N, 0.0)
    G = np.sqrt((gain_f ** 2 * Pm + np.minimum(N, P)) / P)
    return np.fft.irfft(X * G, n=len(x))


def _envelope(x):
    X = np.fft.fft(x)
    H = np.zeros(len(x)); H[0] = 1; H[1:len(x) // 2] = 2; H[len(x) // 2] = 1
    e = np.abs(np.fft.ifft(X * H))
    k = np.ones(32) / 32
    return np.convolve(e, k, mode="same")


def _events(xh, e, k=4.5, gap=100, pre=32, dmin=96, dmax=420):
    """Impacts = clusters of samples with |xh| > k robust sigma; grain = onset-pre .. envelope decayed."""
    sig = np.median(np.abs(xh)) / 0.6745 + 1e-12
    idx = np.where(np.abs(xh) > k * sig)[0]
    if len(idx) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    cut = np.where(np.diff(idx) > gap)[0]
    first = np.concatenate([idx[:1], idx[cut + 1]])
    last = np.concatenate([idx[cut], idx[-1:]])
    lev = 1.5 * np.median(e)
    starts, ends = first - pre, []
    for a, b in zip(first, last):
        q = np.where(e[b:min(b + dmax, len(e))] < lev)[0]
        d = (b - a) + (q[0] if len(q) else dmax)
        ends.append(a + int(min(max(d, dmin), dmax)))
    ends = np.array(ends)
    ends = np.minimum(ends, np.append(starts[1:], ends[-1]))   # never run into the next impact
    return starts, ends


def _taper(L, a, b):
    w = np.ones(L)
    a = min(a, L // 2); b = min(b, L - a)
    if a > 0:
        w[:a] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(a) + 0.5) / a)
    if b > 0:
        w[L - b:] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(b) + 0.5) / b)
    return w


def _retime(xh, s, u, rng):
    """Re-place impacts of high-band signal xh with spacing x s (s = rpm_from/rpm_to); fill background."""
    n = len(xh)
    e = _envelope(xh)
    starts, ends = _events(xh, e)
    ev = starts
    # ---- impact layer: grains [t-pre, t+len) kept intact, start time mapped u + q/s <-> q
    imp = np.zeros(n); wimp = np.zeros(n)
    busy = np.zeros(n, bool)
    if len(ev):
        for t0, t1 in zip(starts, ends):
            busy[max(t0, 0):max(t1, 0)] = True
        span = n / s                                   # input duration that maps into the output window
        reps = int(math.ceil((u + span) / n)) + 1      # periodic extension when speeding up (s < 1)
        jit = rng.normal(0.0, 0.01, size=(reps, len(ev)))
        for m in range(reps):
            for j, (t0, t1) in enumerate(zip(starts, ends)):
                L = t1 - t0
                if L < 24:
                    continue
                tin = t0 + m * n
                q = int(round((tin - u) * s + jit[m, j] * s * n / len(ev)))   # slip jitter ~1 % of spacing
                if q + L <= 0 or q >= n:
                    continue
                g = np.take(xh, np.arange(t0, t1), mode="wrap") * _taper(L, 24, 64)
                w = _taper(L, 24, 64)
                a, b = max(q, 0), min(q + L, n)
                imp[a:b] += g[a - q:b - q]
                wimp[a:b] = np.maximum(wimp[a:b], w[a - q:b - q])
    # ---- background layer: random power-complementary grains from quiet regions
    G, H = 256, 128
    win = np.sin(np.pi * (np.arange(G) + 0.5) / G)
    okpos = np.array([p for p in range(0, n - G, 8) if not busy[p:p + G].any()])
    if len(okpos) < 4:
        okpos = np.arange(0, n - G, 8)
    bg = np.zeros(n + 2 * G)
    for k in range(-1, n // H + 2):
        p = okpos[rng.integers(len(okpos))]
        o = k * H + G
        if 0 <= o and o + G <= len(bg):
            bg[o:o + G] += xh[p:p + G] * win
    bg = bg[G:G + n]
    return imp, wimp, bg, len(ev)


def _one(x, fc, tc, rng):
    x = x.astype(np.float64)
    dc = x.mean()
    xc = x - dc
    X = np.fft.rfft(xc)
    N = _floor(X)
    r = float(tc["rpm"]) / float(fc["rpm"])
    lowmask = np.clip((F_LOW + 100.0 - FREQ) / 200.0, 0.0, 1.0)
    lowmask = 0.5 - 0.5 * np.cos(np.pi * lowmask)
    xl = np.fft.irfft(X * lowmask, n=NW)
    xh = xc - xl

    # ---- force: fitted band curve (dB per log force ratio), applied to the mechanical part only
    lf = math.log(max(float(tc["force_n"]), 1.0) / max(float(fc["force_n"]), 1.0)) / FORCE_REF
    lf = max(-2.0, min(2.0, lf))
    fdb = np.interp(FREQ, np.arange(12) * 1000.0 + 500.0, FORCE_DB) * lf

    if abs(r - 1.0) < 1e-3:
        y = _mech_filter(xc, 10 ** (fdb / 20.0), N)
        return y + dc

    # ---- speed change
    r_eff = r * math.exp(rng.normal(0.0, 0.015))          # slip / speed-ratio uncertainty
    s = 1.0 / r_eff
    span = NW * r_eff
    u = rng.uniform(0.0, NW - span) if span < NW else rng.uniform(0.0, NW)
    b_bg = rng.uniform(0.8, 1.5)                            # rolling / structure noise ~ v^b
    b_imp = b_bg + rng.uniform(-0.2, 0.4)                   # impact force ~ v^(1.2) (Hertz)
    b_low = rng.uniform(1.0, 2.0)                           # shaft-rate forces ~ omega^b
    fcut = rng.uniform(4000.0, 10000.0)                     # over-roll pulse corner at source speed
    tilt = np.sqrt((1 + (FREQ / fcut) ** 2) / (1 + (FREQ / (fcut * r_eff)) ** 2))

    imp, wimp, bg, nev = _retime(xh, s, u, rng)
    # impacts: mechanical, strong -> plain gain + tilt + force curve
    ga = (r_eff ** b_imp) * tilt * 10 ** (fdb / 20.0)
    imp = np.fft.irfft(np.fft.rfft(imp) * ga, n=NW)
    bg = _mech_filter(bg, (r_eff ** b_bg) * tilt * 10 ** (fdb / 20.0), N)
    yh = bg * (1.0 - wimp) + imp
    # low band: time-resampled (frequencies x r), reflect-extended
    t_in = u + np.arange(NW) * r_eff
    ext = np.concatenate([xl, xl[::-1]])
    t_in = np.mod(t_in, 2 * NW)
    yl = np.interp(t_in, np.arange(2 * NW), ext) * (r_eff ** b_low)
    return yh + yl + dc


def _wseed(x, seed):
    v = np.asarray(x[:256], dtype=np.float64)
    h = int(abs(float(np.sum(v * np.arange(1, len(v) + 1)))) * 1e4) % 2147483647
    return [int(seed) % 2147483647, h]


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float32)
    out = np.empty((len(X), NW), dtype=np.float32)
    for i in range(len(X)):
        rng = np.random.default_rng(_wseed(X[i], seed))
        out[i] = _one(X[i], from_cond, to_cond, rng).astype(np.float32)
    return out
