"""Physics simulator of a working-condition change (rpm, torque, radial force) for PU bearing vibration windows.

x(t) = structure-borne vibration (impacts ringing FIXED resonances) + white, partly bursty electrical floor that does
not depend on the condition.  The impact train is re-timed with the shaft (resonances untouched), the structure-borne
part is re-scaled per frequency band, resonance positions and the impact/background ratio move slightly with the radial
force, and the electrical floor is kept.  What the physics leaves open is drawn at random for every window."""
import math
import numpy as np
from scipy.signal import find_peaks

FS = 64000.0
NFFT, HOP = 256, 64
FLOOR_HZ = 14000.0                 # above this the sources show only the condition-independent floor
BPFI = 4.95                        # fastest impact train, sets the minimum event spacing
KNOTS = np.array([0., 400., 900., 1400., 2100., 2800., 3400., 4100., 5000., 5900., 6800., 7800., 8800., 9900., 11000., 12500., 32000.])
RPM_EXP_LO, RPM_EXP_HI = 1.2, 3.2  # PSD ~ rpm^e below / above 900 Hz, on top of the impact-rate increase
FORCE_EXP = 0.8                    # PSD of the structure-borne part ~ F^0.8
SD_F, SD_N, SD_T = 4.5, 6.5, 1.5   # dB spread of the band gains per unit ln F, ln rpm, and per Nm
SD_GLOBAL = 4.0                    # dB spread of the overall level per unit |ln F| (and |ln rpm|)
STIFF_EXP = 0.06                   # resonance frequency ~ F^p, p uniform in [-0.01, 0.06] (Hertz-only limit 1/6)
IMP_MEAN, IMP_SD_F, IMP_SD_N = 0.08, 0.3, 0.3   # impact/background contrast exponent


def _rng(x, seed):
    u = np.frombuffer(np.ascontiguousarray(x, dtype=np.float32).tobytes(), dtype=np.uint32).astype(np.uint64)
    return np.random.default_rng([int(seed) & 0xffffffff, int(u.sum() & np.uint64(0xffffffff))])


def _smooth(v, n):
    k = np.hanning(n + 2)[1:-1]
    return np.convolve(np.pad(v, n // 2, mode="reflect"), k / k.sum(), "same")[n // 2: n // 2 + len(v)]


def _retime(x, alpha, rpm_from):
    """Impact train alpha times faster; each event keeps its own ring-down (no resampling)."""
    n, pre, xf = len(x), 60, 48
    env = _smooth(np.abs(x), 81)
    dmin = int(0.6 * FS / (BPFI * rpm_from / 60.0))
    ev, _ = find_peaks(env, distance=dmin)
    ev = ev - pre
    ev = ev[(ev >= 0) & (ev < n - 2 * xf)]
    starts = np.concatenate([[0], ev]) if len(ev) == 0 or ev[0] > 2 * xf else ev
    ends = np.append(starts[1:], n)
    pos, k, out = 0, 0, np.zeros(n + 4 * n)
    ramp = np.linspace(0.0, 1.0, xf)
    while pos < n:
        a, b = int(starts[k % len(starts)]), int(ends[k % len(starts)])
        L = max(int(round((b - a) / alpha)), 2 * xf)
        seg = x[a:min(b + xf, n)]
        while len(seg) < L + xf:                              # fill a longer gap with the mirrored quiet tail
            m = min(max((b - a) // 2, xf + 1), len(seg))
            tail = seg[-m:][::-1].copy()
            c = min(xf, m)
            tail[:c] = tail[:c] * ramp[:c]
            s = seg.copy()
            s[-c:] = s[-c:] * ramp[:c][::-1]
            s[-c:] += tail[:c]
            seg = np.concatenate([s, tail[c:]]) if m > c else np.concatenate([s, tail])
        seg = seg[:L + xf].copy()
        seg[-xf:] *= ramp[::-1]
        if pos:
            seg[:xf] *= ramp
        out[pos:pos + L + xf] += seg
        pos += L
        k += 1
    return out[:n]


def _one(x, fc, tc, seed):
    rng = _rng(x, seed)
    n = len(x)
    dc = float(x.mean())
    y = x.astype(np.float64) - dc
    ln_n = math.log(tc["rpm"] / fc["rpm"])
    ln_f = math.log(tc["force_n"] / fc["force_n"])
    d_t = tc["torque_nm"] - fc["torque_nm"]
    if abs(ln_n) > 1e-6:
        y = _retime(y, math.exp(ln_n), fc["rpm"])

    # STFT with perfect reconstruction
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT))
    p = np.pad(y, NFFT, mode="reflect")
    idx = np.arange(0, len(p) - NFFT + 1, HOP)
    S = np.fft.rfft(p[idx[:, None] + np.arange(NFFT)] * win, axis=1)
    f = np.fft.rfftfreq(NFFT, 1.0 / FS)
    P = np.abs(S) ** 2
    q = np.pad(P, 1, mode="edge")
    Ps = sum(q[1 + i:q.shape[0] - 1 + i, 1 + j:q.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9.0
    floor = P[:, f > FLOOR_HZ].mean(axis=1, keepdims=True)    # time-varying: catches the mains-locked bursts
    M = np.maximum(Ps - 1.4 * floor, 0.0) * (f < FLOOR_HZ)

    # band gains of the structure-borne part (dB)
    db10 = 10.0 / math.log(10.0)
    mean = np.interp(f, [700.0, 1200.0], [RPM_EXP_LO, RPM_EXP_HI]) * ln_n * db10 + FORCE_EXP * ln_f * db10
    sd = math.sqrt((SD_F * ln_f) ** 2 + (SD_N * ln_n) ** 2 + (SD_T * d_t) ** 2)
    g_db = mean + np.interp(f, KNOTS, rng.normal(0.0, 1.0, len(KNOTS))) * sd + rng.normal() * SD_GLOBAL * math.hypot(ln_f, ln_n)
    # resonance shift with the contact / joint stiffness, realised on the long-term spectrum of the window
    ex = np.interp(f, KNOTS, rng.uniform(-0.01, STIFF_EXP, len(KNOTS)))
    if abs(ln_f) > 1e-6:
        fb = np.fft.rfftfreq(n, 1.0 / FS)
        L = _smooth(np.abs(np.fft.rfft(y)) ** 2, 11)
        lf = np.log(np.maximum(L, 1e-12) + 0.02 * L.mean())
        shift = np.interp(f * np.exp(-ex * ln_f), fb, lf) - np.interp(f, fb, lf)
        g_db = g_db + np.clip(shift * db10, -7.0, 7.0)
    G = 10.0 ** (g_db / 10.0)

    # contrast between impacts and rolling background
    e = np.sqrt(M.sum(axis=1) + 1e-12)
    gam = rng.normal(IMP_MEAN * ln_f, math.sqrt((IMP_SD_F * ln_f) ** 2 + (IMP_SD_N * ln_n) ** 2))
    c = np.clip((e / np.exp(np.log(e).mean())) ** (2.0 * gam), 0.25, 4.0)

    H = np.sqrt((floor + G * c[:, None] * M + 1e-12) / (floor + M + 1e-12))
    H = np.where(f < FLOOR_HZ, H, 1.0)
    F = np.fft.irfft(S * H, NFFT, axis=1) * win
    out, nrm = np.zeros(len(p)), np.zeros(len(p))
    for i, s in enumerate(idx):
        out[s:s + NFFT] += F[i]
        nrm[s:s + NFFT] += win ** 2
    return out[NFFT:NFFT + n] / np.maximum(nrm[NFFT:NFFT + n], 1e-9) + dc


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    return np.stack([_one(x, from_cond, to_cond, seed) for x in X]).astype(np.float32)
