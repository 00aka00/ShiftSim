"""Working-condition simulator for the PU rig: x = mechanical vibration + condition-independent electrical spikes."""
import math
import numpy as np

FS, N = 64000.0, 3200
EDGES = (1000.0, 2400.0, 4600.0, 6900.0, 8600.0)              # band edges between the structural resonances
CENTRE = (600.0, 1500.0, 3400.0, 5900.0, 7800.0, 9800.0)      # dominant resonance of each band
P_SPEED = (0.7, 1.7, 2.0, 1.7, 1.7, 1.9)                      # band amplitude ~ rpm^p (measured load8 vs load9)
SD_SPEED = (1.6, 1.4, 2.3, 1.5, 2.8, 3.7)                     # its measured scatter over bearings, dB, for a 1500:900 ratio (|ln ratio| = 0.51)
SD_TORQUE = (1.3, 0.7, 0.3, 0.4, 0.6, 1.3)                    # band scatter in dB when only the torque changes
P_FORCE = (0.5, 0.35, 0.35, 0.4, 0.45, 0.5)                   # Hertz: stiffness F^1/3 ... impact velocity F^5/6 (unverified)


def _spikes(x, iters=60, fc=13500.0, lam=0.6):
    """Sparse single-sample pulses explaining the band above the last resonance (FISTA deconvolution)."""
    H = np.clip((np.fft.rfftfreq(N, 1 / FS) - fc) / 1500.0, 0, 1)
    b = np.fft.irfft(np.fft.rfft(x, axis=1) * H, N, axis=1)
    thr = lam * np.median(np.abs(b), 1, keepdims=True) / 0.6745
    s = np.zeros_like(x); z = s; t = 1.0
    for _ in range(iters):
        u = z + b - np.fft.irfft(np.fft.rfft(z, axis=1) * H, N, axis=1)
        sn = np.sign(u) * np.maximum(np.abs(u) - thr, 0)
        tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
        z = sn + (t - 1) / tn * (sn - s); s, t = sn, tn
    return s


def _extend(m, need):
    """Continue each row periodically with the lag at which its envelope repeats best."""
    k = np.hanning(128); k /= k.sum()
    L = 2 * N
    e = np.abs(m); e = np.fft.irfft(np.fft.rfft(e, L, axis=1) * np.fft.rfft(k, L), L, axis=1)[:, :N]
    e = e - e.mean(1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, L, axis=1)) ** 2, L, axis=1)[:, :N] / (N - np.arange(N) + 1.0)
    lag = 1600 + ac[:, 1600:2900].argmax(1)
    out = np.zeros((len(m), need + N)); out[:, :N] = m
    xf = 200; w = np.linspace(0, 1, xf)
    for i, g in enumerate(lag):
        p = N
        while p < need + N - N // 2:                         # cross-fade the tail into the copy one lag earlier
            a = p - xf; tail = out[i, a:p].copy()
            src = m[i, N - g - xf:N] if N - g >= xf else m[i, :N]
            n = min(len(src), out.shape[1] - a)
            out[i, a:a + n] = src[:n]
            out[i, a:p] = tail * (1 - w) + src[:xf] * w
            p = a + n
            if n < len(src):
                break
    return out[:, :need]


def _retime(m, ratio, start):
    """WSOLA: the repetition rate is multiplied by `ratio` while the carrier (resonance) stays put."""
    G, hop, S = 512, 256, 160
    need = int(N * ratio) + G + 2 * S + hop + 2
    if need > N:
        ext = _extend(m, need); off = np.zeros(len(m), int)
    else:
        ext = m; off = (start * (N - need)).astype(int)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(G) / G)
    out = np.zeros((len(m), N + G)); nrm = np.zeros(N + G)
    rows = np.arange(len(m))[:, None]; pos = off + S
    k, o = 0, 0
    while o < N + hop:
        if k:
            nat = np.minimum(pos + hop, ext.shape[1] - G)    # natural continuation of the previous grain
            ref = ext[rows, nat[:, None] + np.arange(G - hop)]
            tgt = np.clip(off + S + int(o * ratio), S, ext.shape[1] - G - S)
            cand = ext[rows, tgt[:, None] - S + np.arange(G - hop + 2 * S)]
            nf = 1024
            cc = np.fft.irfft(np.fft.rfft(cand, nf, axis=1) * np.conj(np.fft.rfft(ref, nf, axis=1)), nf, axis=1)[:, :2 * S + 1]
            c2 = np.cumsum(np.pad(cand ** 2, ((0, 0), (1, 0))), 1)
            en = c2[:, G - hop:] - c2[:, :2 * S + 1]
            pos = tgt - S + (cc / np.sqrt(en + 1e-9)).argmax(1)
        st = o - hop
        g = ext[rows, pos[:, None] + np.arange(G)] * w
        a = max(0, -st)
        e = min(G, N + G - st)
        out[:, st + a:st + e] += g[:, a:e]; nrm[st + a:st + e] += w[a:e]
        o += hop; k += 1
    return out[:, :N] / np.maximum(nrm[:N], 1e-3)


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64)
    lr = math.log(to_cond["rpm"] / from_cond["rpm"])
    lf = math.log(to_cond["force_n"] / from_cond["force_n"])
    lt = math.log(to_cond["torque_nm"] / from_cond["torque_nm"])
    n, B = len(X), len(CENTRE)
    raw = X.astype(np.float32)
    U = np.zeros((n, 3)); Z = np.zeros((n, 2 * B + 3)); A = np.zeros((n, 9))
    for i in range(n):                                        # randomness tied to the window content and the seed
        h = int(np.frombuffer(raw[i].tobytes(), np.uint32).sum(dtype=np.uint64) % (2 ** 32))
        r = np.random.default_rng([h, int(seed) % (2 ** 32)])
        U[i] = r.random(3); Z[i] = np.clip(r.standard_normal(2 * B + 3), -2, 2); A[i] = r.standard_normal(9)
    dc = X.mean(1, keepdims=True); x = X - dc
    s = _spikes(x)
    m = x - s
    if abs(lr) > 0.01:
        m = _retime(m, math.exp(lr), U[:, 0])
    # dB gain per window and band
    db = 20 / math.log(10)
    aF, aR, aT = min(abs(lf), 1.5), abs(lr), min(abs(lt) / 2, 1.0)
    gain = np.zeros((n, B))
    for b in range(B):
        sd = math.sqrt((2.0 * aF) ** 2 + (1.96 * aR * SD_SPEED[b]) ** 2 + (aT * SD_TORQUE[b]) ** 2)
        gain[:, b] = db * (P_SPEED[b] * lr + P_FORCE[b] * lf) + sd * Z[:, b]
    gain += (3.5 * aF * Z[:, 2 * B] + 1.0 * aR * Z[:, 2 * B + 1])[:, None]
    # contact stiffness K ~ F^(1/3); a fraction kappa of each modal stiffness sits in the Hertz contacts
    kap = np.clip(0.5 * U[:, 1:2] + 0.12 * Z[:, B:2 * B], 0, 0.8)
    fac = np.sqrt(1 + kap * (math.exp(lf / 3) - 1))
    f = np.fft.rfftfreq(N, 1 / FS); F = np.fft.rfft(m, axis=1)
    cuts = [1 / (1 + np.exp(-(f - e) / (0.04 * e))) for e in EDGES]
    tt = np.arange(N) / FS
    # floor left after the spike removal: only the excess over it is mechanical and scales with the condition
    kw = np.hanning(33); kw /= kw.sum()
    P = np.abs(F) ** 2
    Ps = np.stack([np.convolve(p, kw, "same") for p in P]) + 1e-9
    fl = Ps[:, (f > 10200) & (f < 13200)].min(1, keepdims=True)
    share = np.clip(1 - fl / Ps, 0, 1)                        # mechanical share of the power at each frequency
    y = np.zeros_like(m)
    for b in range(B):
        W = (cuts[b - 1] if b else 1.0) * ((1 - cuts[b]) if b < B - 1 else 1.0)
        hf = 10 ** (gain[:, b:b + 1] / 20)
        full = np.zeros((n, N), complex)
        full[:, :len(f)] = F * W * np.sqrt(hf ** 2 * share + 1 - share); full[:, 1:N // 2] *= 2
        a = np.fft.ifft(full, axis=1)
        df = CENTRE[b] * (fac[:, b:b + 1] - 1)
        y += (a.real if abs(lf) < 0.01 else (a * np.exp(2j * np.pi * df * tt)).real)
    # less load: ball loads (so impacts) scatter more, impulsiveness is uncertain
    knots = np.linspace(0, N, A.shape[1])
    mod = np.stack([np.interp(np.arange(N), knots, A[i]) for i in range(n)])
    k = np.hanning(96); k /= k.sum()
    env = np.sqrt(np.fft.irfft(np.fft.rfft(y ** 2, axis=1) * np.abs(np.fft.rfft(k, N)), N, axis=1).clip(1e-12))
    lev = np.sqrt((y ** 2).mean(1, keepdims=True)) + 1e-9
    g = np.clip(0.2 * aF * Z[:, 2 * B + 2:], -0.3, 0.3)
    e1 = np.maximum(env / lev, 0.1) ** g * np.exp(0.15 * aF * mod)
    z = y * e1
    z *= lev / (np.sqrt((z ** 2).mean(1, keepdims=True)) + 1e-9)
    # electrical spikes: same strength, mains/inverter clock, hence arbitrary phase against the bearing
    roll = (U[:, 2] * N).astype(int)
    s = np.stack([np.roll(s[i], roll[i]) for i in range(n)])
    return (z + s + dc).astype(np.float32)
