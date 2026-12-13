"""Physics simulator of a working-condition change for PU (6203) bearing vibration windows.

transform(X, from_cond, to_cond, seed) -> (n, 3200) float32

Pipeline per window (every window is processed independently, with its own RNG stream):
 1. Noise floor: the accelerometer/acquisition white floor (flat 16-32 kHz) is estimated per window.
    Its level is condition-independent (verified on the sources), so it is kept unchanged.
 2. Speed: impact repetition rates (BPFO/BPFI/BSF/FTF, f_r modulation) scale with rpm, structural
    resonances do not.  WSOLA time-scaling (4 ms grains, correlation-aligned) changes the timing of
    events by r = rpm_to/rpm_from (+ load-dependent rolling slip, small speed jitter) while the
    ringing inside each grain keeps its carrier frequency (resonances fixed).  Slow components
    (period >> grain, e.g. shaft harmonics) are resampled, so they follow the shaft speed.
 3. Energy: a frequency-dependent gain (STFT domain) sets the deterministic part of the spectrum to
    (rpm ratio)^e_s(f) * (force ratio)^(gamma*e_f(f)) * (torque ratio)^e_t of the source spectrum.
    e_s was measured on the sources (900 vs 1500 rpm): ~0.3 below 0.4 kHz (motor/shaft), ~1.75 for
    the impact-excited 1-12 kHz band.  Torque 0.1 -> 0.7 Nm changes nothing measurable (e_t = 0).
    Radial force is not observable in the sources: Hertzian contact physics -> defect impact
    force grows with ball load Q_max ~ F^(0.4..1); gamma is drawn per window in that range.
 4. Load zone: a lower radial force narrows the load zone, which deepens the shaft-rate amplitude
    modulation that already exists (inner-race faults); outer-race (fixed) faults have none to deepen.
 5. Signal is re-composed: scaled signal estimate (spectral subtraction) + fresh white floor at the
    original level, i.e. the SNR changes as the fault energy changes.
"""
import math
import numpy as np
from scipy import signal as sps

FS = 64000.0
NWIN = 3200
GRAIN = 256          # WSOLA grain (4 ms), synthesis hop GRAIN/2
SEARCH = 48          # WSOLA alignment tolerance (samples)
NPS = 128            # STFT frame
NOV = 96             # STFT overlap


def _cond(c):
    return float(c.get("rpm", 1500)), float(c.get("torque_nm", 0.7)), float(c.get("force_n", 1000))


def _exp_speed(f):
    """Amplitude exponent vs rpm, measured on sources (load9 vs load8 band ratios)."""
    e = np.interp(f, [0.0, 400.0, 1200.0, 12000.0, 16000.0], [0.3, 0.3, 1.75, 1.75, 0.0])
    return e


def _slip(force):
    """Rolling-element (cage) slip fraction: grows when the bearing is lightly loaded."""
    return 0.01 * math.sqrt(1000.0 / max(force, 50.0))


def _loop_period(x, env):
    """Loop length for windows that must be extended: the lag (1/2..1 window) at which the impact
    envelope best repeats, so that the looped signal keeps the fault rhythm across the splice."""
    hop = NPS - NOV
    e = env - env.mean()
    m = e.size
    ac = np.fft.irfft(np.abs(np.fft.rfft(e, 2 * m)) ** 2)[:m]
    lo, hi = m // 2, m - 2
    lag = lo + int(np.argmax(ac[lo:hi] / (m - np.arange(lo, hi))))
    return int(min(len(x), lag * hop))


def _wsola(x, r, rng, period):
    """Time-scale one window by rate r (output t <-> input t0 + r t), keeping local carriers."""
    n = len(x)
    H = GRAIN // 2
    K = int(math.ceil(n / H)) + 1
    span = int(r * K * H + GRAIN + 2 * SEARCH + H + 8)
    if span <= n:
        xe = x
        start = int(rng.integers(0, n - span + 1))
    else:
        base = x[:period]
        xe = np.tile(base, int(math.ceil((span + n) / period)) + 1)
        start = int(rng.integers(0, period))
    win = np.hanning(GRAIN + 1)[:GRAIN]
    y = np.zeros(K * H + GRAIN)
    a_prev = start + SEARCH
    y[0:GRAIN] += win * xe[a_prev:a_prev + GRAIN]
    offs = np.arange(-SEARCH, SEARCH + 1)
    for k in range(1, K):
        p = int(round(start + SEARCH + k * H * r))
        nat = xe[a_prev + H:a_prev + H + GRAIN]
        cand = xe[p + offs[:, None] + np.arange(H)[None, :]]
        num = (cand * nat[None, :H]).sum(1)
        den = np.sqrt((cand ** 2).sum(1) + 1e-12)
        a = p + offs[int(np.argmax(num / den))]
        y[k * H:k * H + GRAIN] += win * xe[a:a + GRAIN]
        a_prev = a
    return y[:n]


def _one(x, fc, tc, rng):
    rpm0, tq0, F0 = fc
    rpm1, tq1, F1 = tc
    x = x.astype(np.float64)
    mu = x.mean()
    x = x - mu
    f, _, X0 = sps.stft(x, fs=FS, window="hann", nperseg=NPS, noverlap=NOV, boundary="even", padded=True)
    P0 = np.abs(X0) ** 2
    hi = f > 20000.0
    N0 = np.median(P0[hi].mean(0))              # white floor power per bin (robust over frames)

    # ---- 2. speed / slip: timing of impacts and shaft-rate components
    r = (rpm1 / rpm0) * (1.0 - _slip(F1)) / (1.0 - _slip(F0))
    r *= math.exp(rng.normal(0.0, 0.006))      # speed-control / slip jitter
    band = (f > 1000.0) & (f < 12000.0)
    env0 = np.sqrt(np.maximum(P0[band] - N0, 0.0).sum(0))
    xs = _wsola(x, r, rng, _loop_period(x, env0))

    f, _, X1 = sps.stft(xs, fs=FS, window="hann", nperseg=NPS, noverlap=NOV, boundary="even", padded=True)
    P1 = np.abs(X1) ** 2
    N1 = np.median(P1[hi].mean(0))

    # deterministic (signal) spectra, original and time-scaled
    S0 = np.maximum(P0 - N0, 0.0).mean(1)
    S1 = np.maximum(P1 - N1, 0.0).mean(1)
    ker = np.ones(5) / 5.0
    S0s = np.convolve(S0, ker, mode="same") + 1e-3 * N0
    S1s = np.convolve(S1, ker, mode="same") + 1e-3 * N0

    # ---- 3. energy laws: stationary rolling noise vs. transient impacts
    #  sources: 1-12 kHz background ~ rpm^1.75, but the discrete impacts of several classes only ~rpm^0.5
    rho, phi = rpm1 / rpm0, F1 / F0
    es = _exp_speed(f) * (1.0 + rng.normal(0.0, 0.08))
    ef = _exp_speed(f) / 1.75
    ei = rng.uniform(0.3, 1.0)                  # impact share of the speed exponent
    gb_, gi_ = rng.uniform(0.2, 0.8), rng.uniform(0.4, 1.0)
    corr = np.sqrt(S0s / S1s)                   # undo energy change caused by the re-timing itself
    g_bg = np.clip(rho ** es * phi ** (gb_ * ef) * corr, 0.05, 8.0)
    g_im = np.clip(rho ** (ei * es) * phi ** (gi_ * ef) * corr, 0.05, 8.0)

    # spectral-subtraction signal estimate of the time-scaled window
    Ps = np.maximum(P1 - N1, 0.0)
    Sig = X1 * np.sqrt(Ps / (P1 + 1e-12))
    B = np.median(Ps, axis=1, keepdims=True)    # stationary part per frequency
    Tr = np.maximum(Ps - B, 0.0)                # transient (impact) excess
    num = g_bg[:, None] ** 2 * np.minimum(Ps, B) + g_im[:, None] ** 2 * Tr
    gain = np.sqrt(num / (Ps + 1e-12 * N0 + 1e-30))

    # ---- 4. load-zone modulation (shaft rate) deepening when force drops
    depth = max(0.0, 1.0 - (F1 / F0) ** (1.0 / 3.0)) - max(0.0, 1.0 - (F0 / F1) ** (1.0 / 3.0))
    if abs(depth) > 1e-6:
        env = np.sqrt((np.abs(Sig[band]) ** 2).sum(0) + 1e-12)
        tt = np.arange(env.size) * (NPS - NOV) / FS
        fr = rpm1 / 60.0
        A = np.stack([np.ones_like(tt), np.cos(2 * np.pi * fr * tt), np.sin(2 * np.pi * fr * tt)], 1)
        coef, *_ = np.linalg.lstsq(A, env, rcond=None)
        m = (A[:, 1:] @ coef[1:]) / max(coef[0], 1e-12)
        m = np.clip(m, -0.9, 0.9)
        kappa = 1.5 * depth * rng.uniform(0.5, 1.5)
        am = np.clip(1.0 + kappa * m, 0.2, 2.5)
        am = am / np.sqrt((am ** 2).mean())
        Sig = Sig * am[None, :]

    Y = Sig * gain
    # ---- 5. fresh white floor at the original (condition-independent) level
    noise = (rng.standard_normal(Y.shape) + 1j * rng.standard_normal(Y.shape)) * math.sqrt(N0 / 2.0)
    Y = Y + noise
    _, y = sps.istft(Y, fs=FS, window="hann", nperseg=NPS, noverlap=NOV, boundary=True)
    y = y[:NWIN]
    if y.size < NWIN:
        y = np.pad(y, (0, NWIN - y.size))
    return (y + mu).astype(np.float32)


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    fc, tc = _cond(from_cond), _cond(to_cond)
    out = np.empty((X.shape[0], NWIN), dtype=np.float32)
    for i in range(X.shape[0]):
        # per-window RNG stream: depends on seed and the window content only
        h = int(np.abs(X[i, ::97].astype(np.float64)).sum() * 1e4) % 1000003
        rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, h])
        out[i] = _one(X[i, :NWIN], fc, tc, rng)
    return out
