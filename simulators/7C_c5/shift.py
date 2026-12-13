"""Working-condition simulator: additive sensor effects (offset, EMI spikes, noise floor) are kept, the mechanical
vibration is re-timed, re-scaled per frequency band and its load-dependent resonances are moved.  See NOTES.md."""
import numpy as np

N, FS = 3200, 64000.0
PAD = 448                       # reflect padding -> 4096-point FFT
# band centres (Hz) and amplitude exponents of shaft speed (fitted between 1500 and 900 rpm source data)
BAND = np.array([0, 250, 500, 1000, 1500, 2000, 3400, 5000, 6000, 7800, 10000, 12000, 32000], float)
A_SPEED = np.array([0.1, 0.3, 0.6, 1.1, 1.9, 1.3, 1.9, 1.4, 1.6, 1.5, 2.0, 1.5, 1.5])
LEAK = 0.5                     # share of EMI burst power left in the structural band after spike removal
SD_SPEED = 0.35                 # class-to-class spread of these exponents


def _band_noise(rng, n, f, knots):
    """Smooth zero-mean unit-variance random curves over frequency (n, len(f))."""
    k = len(knots)
    z = rng.standard_normal((n, k))
    i = np.clip(np.searchsorted(knots, f, side="right") - 1, 0, k - 2)
    w = np.clip((f - knots[i]) / (knots[i + 1] - knots[i]), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return z[:, i] * np.sqrt(1 - w) + z[:, i + 1] * np.sqrt(w)


def _split_emi(x):
    """Sparse single-sample EMI spikes: found from the >14 kHz band where the structure does not respond."""
    f = np.fft.rfftfreq(N, 1 / FS)
    hp = np.clip((f - 13000) / 2000, 0, 1)
    X = np.fft.rfft(x, axis=1)
    h = np.fft.irfft(X * hp, n=N, axis=1)
    sig = np.median(np.abs(h), 1, keepdims=True) * 1.5
    peak = np.abs(h).max(1, keepdims=True)
    e = np.zeros_like(x)
    it = 32
    for k in range(it):         # iterative hard thresholding with a falling threshold
        lam = np.maximum(peak * 0.85 ** k, 3 * sig)
        g = e + np.fft.irfft((X - np.fft.rfft(e, axis=1)) * hp, n=N, axis=1) * 1.6
        e = np.where(np.abs(g) > lam, g, 0.0)
    return e


def _smooth(a, w, axis=1):
    """Moving average of odd width w with edge padding."""
    h = w // 2
    p = np.pad(a, ((0, 0), (h + 1, h)), mode="edge")
    c = np.cumsum(p, axis=1)
    return (c[:, w:] - c[:, :-w]) / w


def _retime(x, R):
    """Event spacing scaled by R (= rpm_from / rpm_to) with the ringing itself kept at its own frequency:
    grains are copied 1:1, the read position runs at speed 1 in impacts and faster/slower between them."""
    n = len(x)
    H, L = 128, 256
    env = np.sqrt(_smooth(x ** 2, 101))
    med = np.median(env, 1, keepdims=True)
    w = np.clip((env / med - 1.5) / 1.0, 0, 1)
    mw = np.minimum(w.mean(1, keepdims=True), 0.5)
    r0 = np.maximum((R - mw) / (1 - mw), 0.2)
    tout = np.cumsum(w + (1 - w) * r0, axis=1)
    # periodic-by-reflection continuation when the re-timed record is shorter than the window
    grid = np.arange(0, N + H, H, dtype=float)
    pos = np.empty((n, len(grid)), dtype=int)
    for i in range(n):
        T = tout[i, -1]
        g = np.mod(grid, 2 * T)
        g = np.where(g > T, 2 * T - g, g)
        pos[i] = np.interp(g, tout[i], np.arange(N))
    xp = np.pad(x, ((0, 0), (L, L)), mode="reflect")
    cand = np.arange(-40, 41, 2)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / L)
    out = np.zeros((n, N + 2 * L))
    rows = np.arange(n)[:, None]
    tail = None
    for j in range(len(grid)):
        base = pos[:, j] + L - H
        if tail is not None:
            idx = base[:, None, None] + cand[None, :, None] + np.arange(H)[None, None, :]
            idx = np.clip(idx, 0, xp.shape[1] - 1)
            seg = xp[np.arange(n)[:, None, None], idx]
            c = np.einsum("ncl,nl->nc", seg, tail) / np.sqrt((seg ** 2).sum(2) + 1e-9)
            base = base + cand[c.argmax(1)]
        base = np.clip(base, 0, xp.shape[1] - L - H)
        g = xp[rows, base[:, None] + np.arange(L)]
        out[:, j * H:j * H + L] += g * win
        tail = xp[rows, base[:, None] + H + np.arange(H)]
    return out[:, H:H + N]


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    # one generator per window, keyed on the window content: independent of the other windows in the batch
    f = np.fft.rfftfreq(N + 2 * PAD, 1 / FS)
    knots = np.array([0, 700, 1400, 2400, 3600, 4800, 6000, 7800, 9900, 12000, 32000], float)
    Z1, Z2 = np.empty((n, len(f))), np.empty((n, len(f)))
    S = np.empty((n, 12))
    for i in range(n):
        key = int(np.abs(X[i, :64]).sum() * 1e6) % (2 ** 31)
        rng = np.random.default_rng([int(seed), key])
        S[i] = rng.standard_normal(12)
        Z1[i:i + 1] = _band_noise(rng, 1, f, knots)
        Z2[i:i + 1] = _band_noise(rng, 1, f, knots)
    rs = to_cond["rpm"] / from_cond["rpm"]
    lf = np.log(to_cond["force_n"] / from_cond["force_n"])
    lt = np.log(to_cond["torque_nm"] / from_cond["torque_nm"])
    ls = np.log(rs)

    dc = X.mean(1, keepdims=True)
    emi = _split_emi(X - dc)
    m = X - dc - emi
    # residue of dense EMI bursts in the structural band is also electrical: keep it with the EMI
    pm = _smooth(m ** 2, 49) + 1e-9
    leak = np.clip(2 * LEAK * _smooth(emi ** 2, 49) / pm - 0.5, 0, 1)
    leak = _smooth(leak * (1 - np.sqrt(np.minimum(1, np.median(pm, 1, keepdims=True) / pm))), 17)
    emi, m = emi + leak * m, (1 - leak) * m
    if abs(ls) > 0.01:
        m = _retime(m, 1 / rs)

    # log-amplitude gain of the mechanical part
    lg = ls * (np.interp(f, BAND, A_SPEED)[None] + SD_SPEED * Z2)
    u = S[:, :1]
    # force exponent: higher for the quasi-static contact pulses (low frequency), lower for the resonances,
    # with an uncertain common part and an uncertain band-dependent part
    p = np.interp(f, [600, 3000], [0.7, 0.45])[None] + 0.35 * u + 0.35 * Z1
    lg = lg + lf * p + 0.04 * lt * Z2[:, ::-1]
    # contact-stiffness modes move ~ F^(1/6) at most; fully for the low modes, little for the structural ones
    q = (1 / 6) * np.clip(0.5 + 0.4 * S[:, 1:2], 0, 1) * np.clip((4500 - f) / 2500, 0.2, 1)[None]
    s = np.exp(lf * q)

    mp = np.pad(m, ((0, 0), (PAD, PAD)), mode="reflect")
    M = np.fft.rfft(mp, axis=1)
    P = _smooth(_smooth(np.abs(M) ** 2, 9), 9) + 1e-9
    floor = np.median(P[:, (f > 16000) & (f < 30000)], axis=1, keepdims=True)
    mech = np.maximum(P - floor, 0)
    if abs(lf) > 1e-6:
        src = np.clip(f[None] / s, 0, f[-1])
        mech = np.stack([np.interp(src[i], f, mech[i]) for i in range(n)])
    tgt = np.exp(2 * lg) * mech + floor
    Hf = np.clip(np.sqrt(tgt / P), 0.05, 10)
    y = np.fft.irfft(M * Hf, n=N + 2 * PAD, axis=1)[:, PAD:PAD + N]

    # impact-to-background contrast (load-zone width / impact strength), energy kept
    gam = 0.18 * abs(lf) * S[:, 2:3]
    if abs(lf) > 1e-6:
        env = np.sqrt(_smooth(_smooth(y ** 2, 65), 65)) + 1e-9
        rel = env / np.sqrt((y ** 2).mean(1, keepdims=True) + 1e-12)
        yy = y * np.clip(rel, 0.2, 6) ** gam
        y = yy * np.sqrt((y ** 2).mean(1, keepdims=True) / ((yy ** 2).mean(1, keepdims=True) + 1e-12))
    return (y + emi + dc).astype(np.float32)
