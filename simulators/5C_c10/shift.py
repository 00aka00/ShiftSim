"""Physics simulator of a working-condition change (speed / torque / radial force) for PU bearing vibration."""
import math, zlib
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d

FS, N = 64000.0, 3200
FR, HOP, SEEK = 256, 128, 64                # WSOLA frame / hop / search radius (samples)
F_PWM, EL_ORDER = 7998.0, 10.0              # inverter carrier, its side bands at +-EL_ORDER*f_r (seen in source)
P_LO, P_HI = 0.8, 1.8                       # structure-borne amplitude ~ speed^p
Q_LO, Q_HI = -0.1, 0.3                      # extra speed exponent per octave (longer impact = less HF)
KAPPA = 0.03                                # resonance frequency ~ force^kappa (contact stiffness)
SD0, SD_SPEED, SD_FORCE, SD_TORQ = 0.5, 4.0, 1.8, 0.15   # dB of transmission uncertainty, per unit |ln ratio|
KNOTS = np.array([300., 700., 1300., 2200., 3400., 5800., 7800., 9900., 13000.])
FORCE_DB = np.array([0., 1.4, 3.3, 1.5, 0.6, 1.7, 2.2, 0., 0.5])   # dB per unit ln(force) at the knots
P_LOW, F_LOW = 0.35, 900.0                  # chance that the low band is forced (traverse-time scaled) motion
SPIKE_K = 3.5
F_FLOOR = 16000.0                           # above this only sensor noise is present
UPS = 4


def _interp_rows(U, pos):
    """linear read of rows U at fractional positions pos (both (n, m))."""
    i = np.clip(np.floor(pos).astype(np.int64), 0, U.shape[1] - 2)
    w = (pos - i).astype(np.float32)
    a = np.take_along_axis(U, i, 1); b = np.take_along_axis(U, i + 1, 1)
    return a + w * (b - a)


def _tone(x, f, win, t):
    """Hann-weighted complex amplitude of a line at f, shrunk by the broadband level next to it."""
    amp = lambda ff: (x * win) @ np.exp(-2j * np.pi * ff * t) * 2 / win.sum()
    a = amp(f); d = 4 * FS / N
    nb = 0.5 * (np.abs(amp(f - d)) ** 2 + np.abs(amp(f + d)) ** 2)
    return a * np.clip(1 - 2 * nb / np.maximum(np.abs(a) ** 2, 1e-20), 0, 1)


def _wsola(S, tau):
    """variable-rate overlap-add; tau (n, frames) = nominal source position of every output frame start."""
    n, M = S.shape; F = tau.shape[1]
    out = np.zeros((n, F * HOP + FR), np.float32)
    up = np.sin(0.5 * np.pi * (np.arange(HOP) + 0.5) / HOP).astype(np.float32) ** 2
    pos = np.clip(np.rint(tau[:, 0]).astype(np.int64), 0, M - FR - SEEK - 1)
    out[:, :FR] = np.take_along_axis(S, pos[:, None] + np.arange(FR), 1)
    lag = np.arange(-SEEK, SEEK + 1)
    for k in range(1, F):
        a = k * HOP; prev = out[:, a:a + HOP].copy()
        nom = np.clip(np.rint(tau[:, k]).astype(np.int64), SEEK, M - FR - SEEK - 1)
        blk = np.take_along_axis(S, (nom - SEEK)[:, None] + np.arange(HOP + 2 * SEEK), 1)
        V = np.lib.stride_tricks.sliding_window_view(blk, HOP, axis=1)
        num = np.einsum('ij,ikj->ik', prev, V)
        den = np.sqrt(np.einsum('ikj,ikj->ik', V, V) * (prev ** 2).sum(1)[:, None]) + 1e-12
        c = num / den; b = c.argmax(1); rho = np.clip(c[np.arange(n), b], 0, 1)[:, None]
        pos = nom + lag[b]
        g = np.take_along_axis(S, pos[:, None] + np.arange(FR), 1)
        comp = 1 / np.sqrt(up ** 2 + (1 - up) ** 2 + 2 * rho * up * (1 - up))   # keep the noise power at joints
        out[:, a:a + HOP] = (prev * (1 - up) + g[:, :HOP] * up) * comp
        out[:, a + HOP:a + FR] = g[:, HOP:]
    return out[:, :N]


def _chunk(X, fc, tc, seed):
    n = len(X); X = np.asarray(X, np.float64)
    r = tc['rpm'] / fc['rpm']; lr = math.log(r)
    lf = math.log(tc['force_n'] / fc['force_n'])
    lt = math.log(max(tc['torque_nm'], 0.01) / max(fc['torque_nm'], 0.01))
    K = len(KNOTS)
    Z, U, W = np.empty((n, K + 4)), np.empty((n, 8)), np.empty((n, N), np.float32)
    for i in range(n):                                       # one private random stream per window
        rg = np.random.default_rng([int(seed) & 0x7fffffff, zlib.crc32(X[i].astype(np.float32).tobytes())])
        Z[i] = rg.standard_normal(K + 4); U[i] = rg.random(8); W[i] = rg.standard_normal(N)
    t = np.arange(N) / FS; f = np.fft.rfftfreq(N, 1 / FS); win = np.hanning(N)
    m = X.mean(1, keepdims=True); x = X - m                  # offset = sensor bias: unchanged by the condition

    # 1. inverter side-band lines (electrical: amplitude fixed, frequency follows the shaft)
    f0, f1 = fc['rpm'] / 60, tc['rpm'] / 60
    tone = np.zeros_like(x)
    if r != 1:
        for sg in (-1, 1):
            a = _tone(x, F_PWM + sg * EL_ORDER * f0, win, t)[:, None]
            x = x - (a * np.exp(2j * np.pi * (F_PWM + sg * EL_ORDER * f0) * t)).real
            tone = tone + (a * np.exp(2j * np.pi * (F_PWM + sg * EL_ORDER * f1) * t)).real

    # 2. sensor noise above 16 kHz: one-sample EMI spikes (matching pursuit) + gaussian floor; both do not scale
    kern = np.fft.irfft(f > F_FLOOR, N); k0 = kern[0]
    h = np.fft.irfft(np.fft.rfft(x, axis=1) * (f > F_FLOOR), N, axis=1)
    thr = SPIKE_K * np.median(np.abs(h), axis=1, keepdims=True) / 0.6745
    spikes = np.zeros_like(x)
    for _ in range(6):
        ab = np.abs(h)
        hit = (ab > thr) & (ab >= maximum_filter1d(ab, 9, axis=1, mode='wrap'))
        d = np.where(hit, h / k0, 0.0); spikes += d
        h -= np.fft.irfft(np.fft.rfft(d, axis=1) * (f > F_FLOOR), N, axis=1)
    s0 = np.sqrt((h ** 2).mean(1) / k0)
    x = x - spikes; H = np.fft.rfft(x, axis=1)

    # 3. resonance shift (contact stiffness) by resampling; periodic extension when more source is needed
    warp = np.exp(KAPPA * lf + 0.01 * (abs(lr) + abs(lf)) * Z[:, K])
    Hp = np.zeros((n, UPS * N // 2 + 1), complex); Hp[:, :len(f)] = H
    fine = np.fft.irfft(Hp, UPS * N, axis=1).astype(np.float32) * UPS
    fine = np.concatenate([fine, fine[:, :1]], 1)
    reps = int(math.ceil(max(r, 1.0) * 1.1)) + 1
    ln = reps * N
    if abs(lr) + abs(lf) == 0: warp[:] = 1
    src = _interp_rows(fine, np.mod(np.arange(ln)[None, :] * warp[:, None] * UPS, UPS * N)) if np.any(warp != 1) else np.tile(x.astype(np.float32), (1, reps))

    # 4. time axis: impacts keep their shape (resonances fixed), the gaps between them stretch by 1/r
    en = uniform_filter1d(src.astype(np.float64) ** 2, 64, axis=1, mode='wrap')
    thr = np.maximum(np.quantile(en, 0.88, axis=1), 3 * np.median(en, axis=1))[:, None]
    ev = maximum_filter1d((en > thr).astype(np.float32), 128, axis=1, origin=0)
    fe = np.minimum(ev.mean(1, keepdims=True), 0.9)
    wg = np.clip((1 / r - fe) / (1 - fe), 0.35, 2.6)
    inc = np.where(ev > 0, 1.0, wg)
    inc *= (1 / r) / inc.mean(1, keepdims=True)
    outpos = np.concatenate([np.zeros((n, 1)), np.cumsum(inc, 1)], 1)
    span = np.maximum(outpos[:, N] - N, 0) if r < 1 else np.zeros(n)
    off = U[:, 0] * span
    frames = N // HOP + 1
    tau, emask = np.empty((n, frames)), np.empty((n, N))
    tn = np.arange(N)
    for i in range(n):
        tau[i] = np.interp(np.arange(frames) * HOP + off[i], outpos[i], np.arange(ln + 1))
        emask[i] = np.interp(np.interp(tn + off[i], outpos[i], np.arange(ln + 1)), np.arange(ln), ev[i])
    if r == 1:
        y = src[:, :N].astype(np.float64)
    else:
        y = _wsola(src, tau).astype(np.float64)
        # forced low-frequency motion (ball rolling through the defect) is geometric: its duration scales as 1/r
        lp = 1 / (1 + (f / F_LOW) ** 8)
        fs_ = np.fft.rfftfreq(ln, 1 / FS); low = np.fft.irfft(np.fft.rfft(src, axis=1) / (1 + (fs_ / F_LOW) ** 8), ln, axis=1)
        pk = np.abs(low[:, :N]).argmax(1)
        po = outpos[np.arange(n), pk] - off
        rd = pk[:, None] + (tn[None, :] - po[:, None]) * r
        lowst = _interp_rows(low.astype(np.float32), np.mod(rd, ln - 1))
        pick = (U[:, 1] < P_LOW)[:, None]
        yl = np.fft.irfft(np.fft.rfft(y, axis=1) * lp, N, axis=1)
        y = np.where(pick, y - yl + lowst, y)

    # 5. impact / background balance, then transmission gain: speed law, force law, random smooth mode gains
    ge = np.exp((0.3 * abs(lr) + 0.1 * abs(lf)) * Z[:, K + 1])[:, None]
    y *= 1 + (ge - 1) * uniform_filter1d(emask, 64, axis=1)
    p = P_LO + (P_HI - P_LO) * U[:, 2]; qq = Q_LO + (Q_HI - Q_LO) * U[:, 3]
    sd = SD0 + SD_SPEED * abs(lr) + SD_FORCE * abs(lf) + SD_TORQ * abs(lt)
    ln_g = (p[:, None] + qq[:, None] * np.log2(KNOTS / 3000.0)[None]) * lr + (FORCE_DB * lf + sd * Z[:, :K]) * math.log(10) / 20
    ix = np.interp(np.log(np.maximum(f, 1)), np.log(KNOTS), np.arange(K)); i0 = np.minimum(ix.astype(int), K - 2); w = ix - i0
    G = np.exp(ln_g[:, i0] * (1 - w) + ln_g[:, i0 + 1] * w)
    hf = np.clip((f - 13000.0) / 3000.0, 0, 1)
    G = np.where(G > 1, 1 + (G - 1) * (1 - hf), G)           # never amplify the pure sensor-noise band

    # 6. the sensor floor does not scale: refill what the gain removed
    nz = np.fft.rfft(W, axis=1) * s0[:, None] * np.sqrt(np.clip(1 - G ** 2, 0, 1))
    out = np.fft.irfft(np.fft.rfft(y, axis=1) * G + nz, N, axis=1)
    if r < 1:                                                # half of the windows: spike train locked to the shaft
        for i in np.flatnonzero(U[:, 4] < 0.5):
            j = np.flatnonzero(spikes[i]); v = spikes[i, j]; jj = np.rint(j / r - U[i, 5] * (N / r - N)).astype(int)
            ok = (jj >= 0) & (jj < N); spikes[i] = 0; spikes[i, jj[ok]] = v[ok]
    return (out + spikes + tone + m).astype(np.float32)


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, np.float32)
    parts = [_chunk(X[i:i + 300], from_cond, to_cond, seed) for i in range(0, len(X), 300)]
    return np.concatenate(parts) if parts else np.zeros((0, N), np.float32)
