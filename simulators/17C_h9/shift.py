"""Physics simulator of a motor-speed change for HUSTbearing vibration windows.

transform(X, from_cond, to_cond, seed): X (n, 3200) raw windows of one source condition -> (n, 3200) float32
windows as they would look at the target condition.  See NOTES.md for the model.
"""
import math
import numpy as np

FS = 25600.0          # sampling rate [Hz]
F_DC = (15.0, 30.0)   # below: drift / DC, kept unchanged (not shaft-locked)
F_LO = (600.0, 900.0) # below: shaft-harmonic band, frequency axis scales with speed
BAND = 800.0          # spacing of the fixed-carrier sub-bands of the resonance (impact) region
# Amplitude laws (gain = speed_ratio ** P).  Measured on the source data: shaft band ~ P 8, broadband background
# ~ P 2-5, inner-race impacts ~ P 0-1.  Applying them made the leave-one-domain-out CNN WORSE (see NOTES.md), so
# they are switched off by default: only the kinematics (rates move, resonances stay) is simulated.
P_LO = 0.0            # speed exponent of shaft-harmonic (unbalance/misalignment) vibration
P_BG = 0.0            # speed exponent of stationary broadband background (rubbing, flow, motor noise)
P_IMP = 0.0           # speed exponent of fault-impact amplitudes
C_BG = 1.5            # envelope level (x median) up to which a sub-band is treated as background
TIMESCALE = True      # False: amplitude laws only, no change of rates (diagnostic)
XF = 160              # crossfade length [samples] where the time-compressed read wraps around
JIT = 0.004           # relative jitter of the speed ratio (slip / speed-control uncertainty)
LO_SHAPE = ((60.0, 0.0), (800.0, 0.0))  # log|H(f)| of the low band


def _rpm(c):
    if c.get("rpm") is not None:
        return float(c["rpm"])
    return 59.4 * float(c["set_hz"])


def _ramp(f, a, b):
    """1 below a, 0 above b, raised-cosine in between."""
    t = np.clip((f - a) / (b - a), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(math.pi * t))


def _window_rng(x, seed):
    key = int(np.abs(x[:256].astype(np.float64)).sum() * 1e5) % 2147483647
    return np.random.default_rng([int(seed) % 2147483647, key])


def _interp(z, pos):
    i0 = np.floor(pos).astype(np.int64)
    fr = (pos - i0).astype(np.float32)
    i1 = np.minimum(i0 + 1, z.shape[1] - 1)
    a = np.take_along_axis(z, i0, 1)
    return a + fr * (np.take_along_axis(z, i1, 1) - a)


def _warp(z, pos, P, xf, om=0.0):
    """Read rows z (n, N) at source positions pos in [0, P).  z is demodulated by om (rad/sample) before the linear
    interpolation and remodulated at the read position afterwards (exact for a band around om).  Within xf samples
    after the wrap point the read is cross-faded with the continuation pos + P, so the loop has no seam click."""
    N = z.shape[1]
    if om:
        z = z * np.exp(-1j * om * np.arange(N)).astype(np.complex64)[None, :]
    rd = lambda p: _interp(z, p) * (np.exp(1j * om * p).astype(np.complex64) if om else 1.0)
    y = rd(pos)
    if xf > 0:
        near = pos < xf
        if near.any():
            w = (0.5 - 0.5 * np.cos(math.pi * np.clip(pos / xf, 0.0, 1.0))).astype(np.float32)
            y = np.where(near, w * y + (1.0 - w) * rd(np.where(near, pos + P, 0.0)), y)
    return y


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float32)
    n, N = X.shape
    r0 = _rpm(to_cond) / _rpm(from_cond)
    fr_src = 0.99 * _rpm(from_cond) / 60.0          # source shaft rotation frequency [Hz]
    if abs(r0 - 1.0) < 1e-9:
        return X.copy()

    # per-window randomness (depends only on the window content and the seed)
    rs = np.empty(n)
    off = np.empty(n)
    for i in range(n):
        g = _window_rng(X[i], seed)
        rs[i] = r0 * (1.0 + JIT * g.standard_normal())
        off[i] = g.uniform(0.0, 1.0)

    f = np.fft.fftfreq(N, 1.0 / FS)
    fa = np.abs(f)
    pos_side = (f > 0).astype(np.float32) * 2.0
    pos_side[0] = 1.0
    w_dc = _ramp(fa, *F_DC)
    w_lo = (1.0 - w_dc) * _ramp(fa, *F_LO)
    w_hi = 1.0 - w_dc - w_lo

    mean = X.mean(1, keepdims=True)
    S = np.fft.fft(X - mean, axis=1).astype(np.complex64)
    t = np.arange(N, dtype=np.float64)

    # shaft-synchronous wrap period (an integer number of shaft revolutions inside the window)
    per = FS / fr_src
    xf = min(XF, N // 8)
    room = N - 2 - xf
    P = max(1.0, math.floor(room / per)) * per if per < room else float(room)
    pos = np.mod((rs[:, None] if TIMESCALE else 1.0) * t[None, :] + off[:, None] * P, P)  # source time of each output sample

    out = np.real(np.fft.ifft(S * w_dc[None, :], axis=1))  # drift: unchanged

    # --- shaft-harmonic band: whole frequency axis scales with speed (time compression) + gain
    zlo = np.fft.ifft(S * (w_lo * pos_side)[None, :], axis=1).astype(np.complex64)
    ylo = np.real(_warp(zlo, pos, P, xf))
    kf, kv = np.log([k[0] for k in LO_SHAPE]), np.array([k[1] for k in LO_SHAPE])
    H = lambda ff: np.exp(np.interp(np.log(np.maximum(ff, 1.0)), kf, kv))
    Ylo = np.fft.fft(ylo, axis=1)
    for i in range(n):  # transfer-function correction: harmonic now excites H(f) instead of H(f / r)
        G = rs[i] ** P_LO * H(fa) / H(fa / rs[i])
        Ylo[i] *= G
    out += np.real(np.fft.ifft(Ylo, axis=1))

    # --- resonance band: fixed carriers (resonances do not move), envelopes compressed in time.
    # Non-overlapping sub-bands k (centre k*BAND).  Band k is read at the compressed time pos(t) (all its frequencies
    # scale by r about 0) and then shifted back by -fc*(r-1), so its centre stays at fc and its envelope runs r times
    # faster.  The shift is referenced to the window centre, so at r = 1 the output is the input exactly and the
    # carriers of all bands stay phase-coherent (impulse shape kept) near impacts.
    g_bg = rs[:, None] ** P_BG
    g_imp = rs[:, None] ** P_IMP
    kb = np.floor(fa / BAND + 0.5)
    tc = (t[None, :] - N / 2) * (rs[:, None] - 1.0) / FS
    for k in range(1, int(kb.max()) + 1):
        msk = (kb == k) * w_hi
        if msk.max() < 1e-6:
            continue
        z = np.fft.ifft(S * (msk * pos_side)[None, :], axis=1).astype(np.complex64)
        b = _warp(z, pos, P, xf, 2.0 * math.pi * k * BAND / FS)
        a = np.abs(b) + 1e-12
        L = C_BG * np.median(a, axis=1, keepdims=True)
        s = np.minimum(1.0, L / a)                            # background share of the envelope
        b = b * (g_bg * s + g_imp * (1.0 - s))
        out += np.real(b * np.exp(-2j * math.pi * k * BAND * tc).astype(np.complex64))

    return (out + mean).astype(np.float32)
