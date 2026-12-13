"""Physics simulator of a working-condition change (speed, torque, radial force) for PU bearing vibration.

x = disturbance e(t) (sensor noise + ~52 Hz bursts / single-sample spikes of the inverter, white to 32 kHz; does not
depend on the condition) + mechanical vibration v(t) (below ~14 kHz, carried by structural resonances of the rig).
Only v(t) is changed: rates (speed), level per mode (speed, force), impact/background ratio (force), and a small
detuning of the modes by the contact stiffness (force)."""
import numpy as np

FS = 64000.0
EDGES = np.array([400.0, 900.0, 1700.0, 2600.0, 4700.0, 7000.0, 8600.0, 11000.0])          # borders of the mode bands [Hz]
MODES = np.array([200.0, 600.0, 1350.0, 2100.0, 3350.0, 5900.0, 7800.0, 9900.0, 12000.0])  # rig resonances [Hz]
TOP = 14500.0                                  # above: only disturbance
SPEED_EXP = np.array([0.3, 0.8, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])   # vibration amplitude ~ rpm^p (lowest band: rigid body)
LEVEL_EXP = (-0.1, 0.7)    # all vibration ~ force^p, p drawn per window (rolling noise weakly load dependent)
IMPACT_EXP = (0.0, 0.5)    # extra exponent of the impacts (released elastic load ~ F^(2/3)..F)
DETUNE = 0.08              # modal frequency ~ force^(0..DETUNE); pure Hertz contact mode would be 1/6
JIT_FORCE, JIT_SPEED, JIT_TORQUE = 0.30, 0.45, 0.06   # sd of ln gain per mode per unit |ln ratio|
NFFT, HOP = 128, 32
OVERSUB = 1.5


def _split(x, phase):
    """Wiener split into mechanical vibration v and condition-independent disturbance e = x - v.
    The disturbance is white and bursty: its level per short frame is read above 15 kHz where no mode exists.
    Also returns u: random-phase copy of the disturbance power that the split loses to v (|1-g| of it is put back
    when v is scaled by g, so that the output power is g^2 (P-N) + N)."""
    n, T = x.shape
    pad = NFFT
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT))
    starts = np.arange(0, xp.shape[1] - NFFT + 1, HOP)
    fr = xp[:, starts[:, None] + np.arange(NFFT)] * win
    S = np.fft.rfft(fr, axis=2)
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    P = np.abs(S) ** 2
    N = P[:, :, f > 15000.0].mean(2, keepdims=True)
    Ps = P.copy()                                   # smooth over 3 bins / 3 frames to tame musical noise
    Ps[:, :, 1:-1] = 0.25 * P[:, :, :-2] + 0.5 * P[:, :, 1:-1] + 0.25 * P[:, :, 2:]
    Ps[:, 1:-1] = 0.25 * Ps[:, :-2] + 0.5 * Ps[:, 1:-1] + 0.25 * Ps[:, 2:]
    Ns = N.copy()
    Ns[:, 1:-1] = 0.25 * N[:, :-2] + 0.5 * N[:, 1:-1] + 0.25 * N[:, 2:]
    W = np.clip(1 - OVERSUB * Ns / np.maximum(Ps, 1e-20), 0, 1) * (f < TOP)
    U = S * np.sqrt(W * (1 - W)) * np.exp(2j * np.pi * phase)[:, None, :]
    return _ola(S * W, win, starts, xp.shape, pad, T), _ola(U, win, starts, xp.shape, pad, T)


def _ola(S, win, starts, shape, pad, T):
    V = np.fft.irfft(S, NFFT, axis=2) * win
    v = np.zeros(shape)
    nrm = np.zeros(shape[1])
    for j, s in enumerate(starts):
        v[:, s:s + NFFT] += V[:, j]
        nrm[s:s + NFFT] += win ** 2
    return (v / np.maximum(nrm, 1e-6))[:, pad:pad + T]


def _bands(T):
    """Smooth partition of unity over the positive FFT bins, one column per mode."""
    f = np.arange(T // 2 + 1) * FS / T
    up = [np.ones_like(f)]
    for e in EDGES:
        up.append(1 / (1 + np.exp(-np.clip((f - e) / (0.03 * e), -50, 50))))
    up.append(np.zeros_like(f))
    return [up[i] - up[i + 1] for i in range(len(up) - 1)]


def _take(b, pos):
    """Linear interpolation of complex baseband rows at circular positions."""
    T = b.shape[1]
    i = np.floor(pos).astype(int)
    w = pos - i
    return (1 - w) * np.take_along_axis(b, i % T, 1) + w * np.take_along_axis(b, (i + 1) % T, 1)


def _row_rng(xr, seed):
    """Generator from the seed and the window's own bytes, so a window never depends on its batch."""
    h = np.frombuffer(np.ascontiguousarray(xr, dtype=np.float32).tobytes(), dtype=np.uint32)
    k = int(np.bitwise_xor.reduce(h)), int(h.sum(dtype=np.uint32))
    return np.random.default_rng([int(seed) % (2 ** 31), k[0], k[1]])


def _smooth(a, m):
    c = np.cumsum(np.pad(a, ((0, 0), (m, m)), mode="reflect"), axis=1)
    return (c[:, 2 * m:] - c[:, :-2 * m]) / (2 * m)


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    out = [_chunk(X[i:i + 100], from_cond, to_cond, seed) for i in range(0, len(X), 100)]
    return np.concatenate(out) if out else np.zeros_like(X)


def _chunk(X, fc, tc, seed):
    n, T = X.shape
    nb = len(MODES)
    r = float(tc["rpm"]) / float(fc["rpm"])
    lr = np.log(r)
    lf = np.log(float(tc["force_n"]) / float(fc["force_n"]))
    lt = np.log(float(tc["torque_nm"]) / float(fc["torque_nm"]))
    mean = X.mean(1, keepdims=True).astype(np.float64)        # amplifier offset: kept

    # random physics per window
    p, q, kap, t0 = np.zeros(n), np.zeros(n), np.zeros((n, nb)), np.zeros(n)
    eps, phase = np.zeros((n, nb)), np.zeros((n, NFFT // 2 + 1))
    for i in range(n):
        g = _row_rng(X[i], seed)
        p[i], q[i] = g.uniform(*LEVEL_EXP), g.uniform(*IMPACT_EXP)
        kap[i] = g.uniform(0, DETUNE) * g.uniform(0, 1, nb)
        t0[i] = g.uniform(0, T)
        sd = np.sqrt((JIT_FORCE * lf) ** 2 + (JIT_SPEED * lr) ** 2 + (JIT_TORQUE * lt) ** 2)
        eps[i] = sd * g.standard_normal(nb)
        phase[i] = g.uniform(0, 1, NFFT // 2 + 1)
    v, u = _split(X - mean, phase)
    e = X - mean - v
    kap[:, :2] = 0                                             # rigid-body band is not a contact mode
    pos = np.arange(T)[None] * r + (t0[:, None] if abs(lr) > 1e-9 else 0.0)
    t = np.arange(T) / FS

    Fv = np.fft.fft(v, axis=1)
    Fu = np.fft.fft(u, axis=1)
    y = np.zeros_like(v)
    for b, mask in enumerate(_bands(T)):
        M = np.zeros(T)
        M[:T // 2 + 1] = 2 * mask
        M[0] = mask[0]
        M[T // 2] = 0
        base = np.fft.ifft(Fv * M, axis=1) * np.exp(-2j * np.pi * MODES[b] * t)    # demodulate the mode
        if abs(lf) > 1e-9:                        # impacts (envelope above the window's median) lose more with force
            env = _smooth(np.abs(base) ** 2, 32)
            s = np.clip(1 - 2 * np.median(env, axis=1, keepdims=True) / np.maximum(env, 1e-20), 0, 1)
            base = base * np.exp(lf * q[:, None] * s)
        if abs(lr) > 1e-9:                        # speed: event rates scale, mode frequency does not
            base = _take(base, pos)
        f2 = MODES[b] * np.exp(kap[:, b] * lf)
        gain = np.exp(p * lf + SPEED_EXP[b] * lr + eps[:, b])
        y += np.real(base * np.exp(2j * np.pi * f2[:, None] * t)) * gain[:, None]
        y += np.real(np.fft.ifft(Fu * M, axis=1)) * np.maximum(1 - gain, 0)[:, None]
    return (mean + e + y).astype(np.float32)
