"""Physics simulator of a working-condition change (speed, load) for PU bearing vibration. See NOTES.md."""
import numpy as np
from scipy import signal, ndimage

FS = 64000.0
N = 3200
WIN, HOP = 128, 32                 # short STFT used to separate the impulsive electrical noise
F_EMI = 14000.0                    # above this the accelerometer signal holds only electrical (speed-independent) noise
GR, GH, SR = 256, 128, 40          # event-preserving overlap-add: grain, hop, similarity search (samples)
# d(amplitude dB) per ln(force ratio), 0..12 kHz: median over classes of the load7 -> load8 change
F_KHZ = np.array([0, .75, 1.25, 2.0, 2.75, 3.25, 3.75, 4.75, 5.75, 6.25, 7.0, 7.75, 8.25, 9.0, 12.0])
F_DB = np.array([0, 1.8, 3.0, 0.8, 0.0, 0.5, 0.5, 0.0, 0.5, 1.5, 1.0, 4.0, 2.0, -1.0, -1.0])
FORCE_EXP = 0.055                  # resonances in 2.5-6.5 kHz follow contact stiffness: f ~ F^0.055 (7 -> 8: +5 %)


def _rngs(X, seed):
    """One generator per window, from the seed and the window's own samples."""
    b = np.ascontiguousarray(X, dtype=np.float32).view(np.uint32).astype(np.uint64)
    w = np.arange(X.shape[1], dtype=np.uint64) * np.uint64(2654435761) + np.uint64(40503)
    h = (b * (w | np.uint64(1))).sum(1)
    return [np.random.default_rng([int(seed) & 0xFFFFFFFF, int(v >> np.uint64(32)), int(v & np.uint64(0xFFFFFFFF))]) for v in h]


def _separate(X):
    """x = mechanical + electrical: the electrical bursts are white, so their in-band power is read above F_EMI."""
    f, _, Z = signal.stft(X, FS, nperseg=WIN, noverlap=WIN - HOP, axis=1)
    P = np.abs(Z) ** 2
    noise = P[:, f >= F_EMI].mean(1, keepdims=True)
    G = np.clip(1.0 - 1.3 * noise / np.maximum(ndimage.uniform_filter1d(P, 3, axis=2), 1e-20), 0.0, 1.0)
    G *= np.clip((F_EMI + 500.0 - f) / 1000.0, 0.0, 1.0)[None, :, None]
    M = signal.istft(Z * G, FS, nperseg=WIN, noverlap=WIN - HOP, time_axis=2, freq_axis=1)[1]
    if M.shape[1] < N:
        M = np.pad(M, ((0, 0), (0, N - M.shape[1])))
    return M[:, :N]


def _smooth_psd(M, width):
    f = np.fft.rfftfreq(N, 1.0 / FS)
    P = np.abs(np.fft.rfft(M * np.hanning(N), axis=1)) ** 2
    P = ndimage.gaussian_filter1d(P, width / f[1], axis=1, mode="nearest")
    return f, P + 1e-4 * P.mean(1, keepdims=True)


def _lookup(tab, pos):
    """Row-wise linear interpolation of tab (n, L) at fractional column positions pos (n, K)."""
    i = np.clip(np.floor(pos).astype(int), 0, tab.shape[1] - 2)
    a = np.clip(pos - i, 0.0, 1.0)
    return np.take_along_axis(tab, i, 1) * (1 - a) + np.take_along_axis(tab, i + 1, 1) * a


def _time_map(M, r, start):
    """Input time tau(t) (n, N): total dilation r, but impacts (high envelope) run at their own natural pace."""
    sos = signal.butter(2, [800.0, 12000.0], "bandpass", fs=FS, output="sos")
    env = np.sqrt(ndimage.uniform_filter1d(signal.sosfiltfilt(sos, M, axis=1) ** 2, 96, axis=1))
    env = ndimage.maximum_filter1d(env, 128, axis=1, origin=-32)
    env = ndimage.uniform_filter1d(env, 64, axis=1)
    med = np.median(env, axis=1, keepdims=True) + 1e-12
    u = 1.0 / (1.0 + (env / (2.0 * med)) ** 4) + 0.02
    m = 1.0 + (r - 1.0) * u / u.mean(1, keepdims=True)         # local dilation per input sample
    m = np.maximum(m, 0.1)
    m *= r / m.mean(1, keepdims=True)
    T = np.concatenate([np.zeros((len(M), 1)), np.cumsum(m, 1)], 1)  # output time of each input sample, 0..rN
    out = np.arange(N + GR)[None] + start[:, None] * np.maximum(r * N - N, 0.0)
    tau = np.empty((len(M), N + GR))
    grid = np.arange(N + 1.0)
    for k in range(len(M)):
        tau[k] = np.interp(out[k], T[k], grid)
    return tau


def _stretch(M, tau):
    """WSOLA along tau: local waveforms (resonances, ring-down) keep their true frequencies."""
    n = len(M)
    pad = GR + SR + 8
    S = np.pad(M, ((0, 0), (pad, pad)), mode="reflect")
    win = signal.get_window("hann", GR)
    Y = np.zeros((n, N + 3 * GR))
    W = np.zeros(N + 3 * GR)
    lags = np.arange(-SR, SR + 1)
    cols = np.arange(GR)
    prev = None
    for k in range(N // GH + 2):
        ctr = np.clip(tau[:, min(k * GH, tau.shape[1] - 1)], 0, N - 1)
        base = np.rint(ctr).astype(int) - GH + pad
        if prev is not None:
            nat = prev + GH                                  # natural continuation of the previous grain
            nat = np.minimum(nat, S.shape[1] - GR)
            ref = np.take_along_axis(S, nat[:, None] + cols[None, :GH], 1)
            lo = np.clip(base - SR, 0, S.shape[1] - GR - 2 * SR - 1)
            seg = np.take_along_axis(S, lo[:, None] + np.arange(GH + 2 * SR)[None], 1)
            v = np.lib.stride_tricks.sliding_window_view(seg, GH, axis=1)
            c = np.einsum("nlh,nh->nl", v, ref)
            e = np.sqrt((v ** 2).sum(2) + 1e-12)
            best = lo + (c / e).argmax(1)
            base = np.where(np.abs(nat - base) <= 12, nat, best)  # natural pace: copy without search
        g = np.take_along_axis(S, base[:, None] + cols[None], 1)
        Y[:, k * GH:k * GH + GR] += g * win
        W[k * GH:k * GH + GR] += win
        prev = base
    return (Y / np.maximum(W, 1e-6))[:, GH:GH + N]


def _fft_gain(X, G):
    return np.fft.irfft(np.fft.rfft(X, axis=1) * G, N, axis=1)


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return X.reshape(0, N).copy()
    r = float(from_cond["rpm"]) / float(to_cond["rpm"])       # time dilation of everything kinematic
    lf = np.log(float(to_cond["force_n"]) / float(from_cond["force_n"]))
    if abs(r - 1.0) < 1e-3 and abs(lf) < 1e-3:
        return X.copy()                                       # torque alone does not change the vibration (load6 = load8)
    out = np.empty((len(X), N), dtype=np.float32)
    for i in range(0, len(X), 256):
        out[i:i + 256] = _block(X[i:i + 256], r, lf, int(seed))
    return out


def _block(X, r, lf, seed):
    n = len(X)
    rng = _rngs(X, seed)
    U = np.array([g.random(8) for g in rng])
    nodes = np.array([g.standard_normal(14) for g in rng])
    X = X.astype(np.float64)
    dc = X.mean(1, keepdims=True)
    M = _separate(X - dc)
    E = X - dc - M                                            # electrical noise: untouched by speed and load
    f, S = _smooth_psd(M, 150.0)
    lr = np.log(r)

    # ---- radial force: contact stiffness moves the 2.5-6.5 kHz modes, transmission gain per band
    LG = np.zeros((n, len(f)))                                # log amplitude gain
    if abs(lf) > 1e-3:
        band = np.interp(f, [1800.0, 2600.0, 6300.0, 7300.0], [0.0, 1.0, 1.0, 0.0])
        warp = np.exp(-band[None] * lf * FORCE_EXP * (0.7 + 0.6 * U[:, :1]))
        Sw = _lookup(S, f[None] * warp / f[1])
        LG += 0.5 * np.log(Sw / S) + np.log(10.0) / 20.0 * lf * np.interp(f, 1e3 * F_KHZ, F_DB)[None]
    # ---- speed: impact velocity ~ v, contact pulses longer at low speed (more loss at high frequency)
    if abs(lr) > 1e-3:
        p0, p1 = 0.6 + 0.8 * U[:, 1:2], 1.2 * U[:, 2:3]
        LG += -lr * (p0 + p1 * np.minimum(f, 12000.0)[None] / 10000.0)
        slip = 1.0 + 0.02 * (U[:, 3] - 0.5)
        tau = _time_map(M, r * slip[:, None], U[:, 4])
        # kinematic low-frequency part (ball-pass waveform, shaft-order tones): stretched as a waveform
        fc = np.where(U[:, 5] < 0.6, 700.0 + 2500.0 * U[:, 5], 0.0)[:, None]
        lowf = 1.0 / (1.0 + (f[None] / np.maximum(fc, 1e-3)) ** 8)
        ML = _fft_gain(M, lowf)
        MH = M - ML
        YH = _stretch(MH, tau)
        t0 = U[:, 4] * np.maximum(N - N / (r * slip), 0.0)
        pos = t0[:, None] + np.arange(N)[None] / (r * slip[:, None])
        pos = np.abs(pos)
        pos = np.where(pos > N - 1, 2 * (N - 1) - pos, pos)
        YL = _lookup(ML, np.clip(pos, 0, N - 1))
        # the structure's response stays put: partly re-impose the original spectral envelope on the dilated tones
        kappa = U[:, 6:7]
        Sd = _lookup(S, np.minimum(f[None] * r, f[-1]) / f[1])
        GL = kappa * 0.5 * np.log(S / Sd) * (f[None] < 3000.0)
        GL = np.clip(GL, -2.0, 2.0) - lr * (0.2 + 0.8 * U[:, 7:8])
        M = YH + _fft_gain(YL, np.exp(GL))
    # ---- unknown transmission details: smooth random gain, sd ~ 1.5 dB per unit of change
    ks = np.linspace(0.0, 13000.0, nodes.shape[1])
    amt = 0.17 * min(1.0, 2.0 * abs(lr)) + 0.06 * min(1.0, abs(lf))
    pos = np.minimum(f, 13000.0)[None] / ks[1] * np.ones((n, 1))
    LG += amt * _lookup(nodes, pos)
    Y = _fft_gain(M, np.exp(np.clip(LG, -4.0, 2.5)))
    return (Y + E + dc).astype(np.float32)
