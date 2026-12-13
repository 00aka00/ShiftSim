"""Working-condition simulator for PU bearing vibration.  x = (mechanical vibration) + (inverter EMI spikes / floor).
EMI (flat spectrum, seen above 13 kHz) does not depend on the condition and is kept; only the vibration part is changed:
impact repetition (speed), level law (speed^~2, force^n), contact-stiffness mode shift (force^k, 0<=k<=1/6),
modal gain scatter, load-zone modulation."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import stft, istft

FS, N, NFFT = 64000.0, 3200, 8192
FREQ = np.fft.rfftfreq(NFFT, 1 / FS)
KNOT = np.array([0, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7200, 8500, 10000, 12000, 32000.0])  # random-curve knots, Hz
SPEED_EXP_LO, SPEED_EXP_HI, F_LO, F_HI = 0.6, 1.9, 600.0, 1300.0   # amplitude ~ rpm^n, fitted on load8 vs load9
FORCE_EXP, FORCE_EXP_SD = 0.35, 0.4      # impact/roughness force ~ F^(1/3) (waviness * contact stiffness) ... F^1 (full unloading)
MODE_EXP, MODE_EXP_SD, MODE_EXP_MAX = 0.03, 0.04, 1 / 6   # Hertz: K ~ F^(1/3) -> f ~ F^(1/6) if the contact is the only spring


def split(X):
    """STFT Wiener split; per-frame EMI level from 13.5-31 kHz (broadband spikes live in single frames)."""
    f, _, Z = stft(X, FS, nperseg=128, noverlap=96, axis=1)
    P = np.abs(Z) ** 2
    hf = (f > 13500) & (f < 31000)
    nl = P[:, hf].mean(1, keepdims=True)
    Ps = gaussian_filter1d(P, 0.7, axis=2)
    Ps = np.maximum(Ps, 0.5 * P)
    W = np.clip(1 - 2.5 * gaussian_filter1d(nl, 0.7, axis=2) / np.maximum(Ps, 1e-20), 0, 1)
    W[:, f > 14500] = 0
    _, v = istft(Z * W, FS, nperseg=128, noverlap=96, freq_axis=1, time_axis=2)
    return v[:, :X.shape[1]]


def retime(v, r, rng):
    """Change the event rate by r = new period / old period without moving resonances: the signal is cut at quiet points,
    segments keep their own time scale, and are re-placed at r times their spacing (truncated tail / quiet-tail fill)."""
    if abs(r - 1) < 1e-3:
        return v
    v = np.roll(v, -int(rng.integers(N)))
    e = uniform_filter1d(v * v, 97, mode='wrap')
    cuts, p = [0], 0
    while p < N - 700:
        a = p + 300
        p = a + int(np.argmin(e[a:min(a + 400, N)]))
        cuts.append(p)
    ends = cuts[1:] + [N]
    L, pieces, pos, xf = 0, [], [], 32
    ramp = np.ones(N + 8 * xf)
    order, i = len(cuts), 0
    out = np.zeros(4 * N)
    nrm = np.zeros(4 * N)
    t = 0.0
    while t < N + xf:
        s, en = cuts[i % order], ends[i % order]
        m = en - s
        idx = np.arange(s - xf, en + xf)
        slot = max(int(round(m * r)), 4 * xf)
        need = slot + 2 * xf
        if need <= len(idx):
            # keep the strongest part of the event
            c = int(np.argmax(e[s:en]))
            st = min(max(c - slot // 3, 0), m - slot) if m > slot else 0
            idx = idx[st:st + need]
        else:                                     # fill with ping-pong of the quieter ends
            h = max(m // 3, 2 * xf)
            tail, parts, k = np.arange(en + xf - h, en + xf), [idx], len(idx)
            d = -1
            while k < need:
                parts.append(tail[::d]); k += h; d = -d
            idx = np.concatenate(parts)[:need]
        w = np.ones(need)
        w[:2 * xf] = (np.arange(2 * xf) + 0.5) / (2 * xf)
        w[-2 * xf:] = w[:2 * xf][::-1]
        a = int(round(t))
        out[a:a + need] += w * v[idx % N]
        nrm[a:a + need] += w
        t += slot
        i += 1
    return (out / np.maximum(nrm, 1e-6))[2 * xf:2 * xf + N]


def min_phase(logg):
    """Minimum-phase frequency response with log-magnitude logg (so moved modes keep causal ringing)."""
    c = np.fft.irfft(logg, NFFT)
    c[1:NFFT // 2] *= 2
    c[NFFT // 2 + 1:] = 0
    return np.exp(np.fft.rfft(c, NFFT))


def curve(rng, sd):
    return np.interp(FREQ, KNOT, rng.normal(0, 1, len(KNOT)) * sd)


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float64)
    ls = math.log(to_cond['rpm'] / from_cond['rpm'])
    lf = math.log(to_cond['force_n'] / from_cond['force_n'])
    lt = math.log(to_cond['torque_nm'] / from_cond['torque_nm'])
    df, ds, dt = abs(lf) / math.log(2.5), abs(ls) / math.log(5 / 3), abs(lt) / math.log(7)
    # dB scatter of modal gains: session drift + what speed (observed 8 vs 9) / torque (6 vs 8) / force (assumed) add
    sd_mode = math.sqrt(1 + (2 * ds) ** 2 + (0.7 * dt) ** 2 + (3 * df) ** 2)
    lo = np.clip((FREQ - F_LO) / (F_HI - F_LO), 0, 1)
    speed_gain = ls * (SPEED_EXP_LO + (SPEED_EXP_HI - SPEED_EXP_LO) * lo)
    V = split(X)
    Y = np.empty((len(X), N), np.float32)
    han = np.hanning(512)
    for i in range(len(X)):
        key = int(np.frombuffer(X[i].astype(np.float32).tobytes(), np.uint32).astype(np.uint64).sum())
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, key & 0xFFFFFFFF])
        x, v = X[i], V[i]
        emi = x - v
        slip = 1 + abs(rng.normal(0, 0.004)) * df * (1 if lf < 0 else -1)      # lighter load -> a little more cage slip
        v = retime(v, math.exp(-ls) * (slip if abs(ls) > 1e-3 else 1.0), rng)
        # load zone narrows / contact gets lost when force drops -> deeper modulation at shaft rate and impact rate
        if df > 1e-6:
            rev = FS * 60 / to_cond['rpm']
            sg = -math.copysign(1.0, lf)
            for sig, a in ((0.1 * rev, sg * abs(rng.normal(0, 0.3)) * df), (0.012 * rev, rng.normal(0, 0.15) * df)):
                e = gaussian_filter1d(v * v, sig, mode='reflect')
                g = np.clip(e / max(e.mean(), 1e-20), 0.05, 20) ** (0.5 * a)
                v = v * g * math.sqrt((v * v).mean() / max((v * v * g * g).mean(), 1e-20))
        logg = speed_gain + curve(rng, sd_mode) * math.log(10) / 20
        n_f = rng.normal(FORCE_EXP, FORCE_EXP_SD)
        logg = logg + n_f * lf + rng.normal(0, 0.1) * (1 + ds)
        if df > 1e-6:                               # mode shift: A(f / q) / A(f), A = smooth spectral envelope of vibration
            fr = np.lib.stride_tricks.sliding_window_view(v, 512)[::128] * han
            A = np.abs(np.fft.rfft(fr, axis=1)) ** 2
            A = gaussian_filter1d(A.mean(0), 0.8)
            la = 0.5 * np.log(A + 1e-4 * A.max())
            fa = np.fft.rfftfreq(512, 1 / FS)
            k = np.clip(MODE_EXP + curve(rng, MODE_EXP_SD * 0.6) + rng.normal(0, MODE_EXP_SD), 0, MODE_EXP_MAX)
            q = np.exp(k * lf)
            logg = logg + np.interp(FREQ / q, fa, la) - np.interp(FREQ, fa, la)
        logg = np.clip(logg, -3.5, 3.5)
        logg[FREQ > 15000] = logg[FREQ <= 15000][-1]
        pad = (NFFT - N) // 2                       # reflect padding avoids edge transients
        vv = np.fft.irfft(np.fft.rfft(np.pad(v, (pad, NFFT - N - pad), mode='reflect')) * min_phase(logg), NFFT)
        Y[i] = emi + vv[pad:pad + N]
    return np.nan_to_num(Y)
