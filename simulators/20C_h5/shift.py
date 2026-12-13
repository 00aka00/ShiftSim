"""Physics simulator of a shaft-speed change for HUST bearing vibration windows (25.6 kHz, 3200 samples).

Model: x(t) = kinematic part (shaft harmonics, fault-impact repetition, AM at f_r / cage rate: all locked to the
shaft angle) exciting a speed-independent structure (resonances above ~1 kHz), plus a speed-dependent amplitude law.
  1. Time-warp the window by rho = rpm_to / rpm_from (shaft-angle resampling): every speed-locked event and its
     modulation moves exactly with speed (impact spacing, envelopes, harmonics f -> rho f).
  2. Above ~1 kHz (resonance region) the warped content is returned to its original frequency band by a band-wise
     single-sideband shift of the analytic signal: the envelope (impact timing at the new rate) is untouched, but
     the carrier (structural resonance) does not move with speed.
  3. Frequency-dependent amplitude law |H| ~ speed^(g(f)/2): exponents g(f) are a smooth table fitted on the
     70/75/80 Hz sources (power-vs-speed per band after steps 1-2).
  4. Small random slip / gain jitter (seeded, derived from the window itself) for robustness.
"""
import numpy as np
from scipy.signal import resample_poly

FS = 25600.0
N = 3200
# power-law exponents (power ~ speed^g), at band centres (Hz); fitted on the sources
G_F = np.array([50.0, 150.0, 300.0, 550.0, 850.0, 1250.0, 1750.0, 2500.0, 3500.0, 4500.0, 5750.0, 7250.0, 9000.0, 11400.0])
G_E = np.array([12.0, 18.0, 7.0, 6.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.5, 6.5, 5.0, 6.5, 4.0])
F_LO, F_HI = 720.0, 820.0        # transition: kinematic (moves with speed) -> structural (fixed) frequency region
BW = 200.0                      # sub-band spacing for the carrier restoration
F_T1, F_T2 = 10000.0, 12000.0  # shift tapers to 0 here: the anti-alias roll-off stays where it is
UP = 8                          # oversampling for the time warp
SLIP_JIT = 0.003                # relative speed jitter
GAIN_JIT = 0.0                  # dB-ish jitter of the spectral exponent


def _rng(x, seed):
    h = np.frombuffer(np.ascontiguousarray(x, dtype=np.float32).tobytes(), dtype=np.uint32)
    k = int(h[::7].astype(np.uint64).sum() % np.uint64(2 ** 31))
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, k])


def _warp(x, rho, t0):
    """y[n] = x(t0 + rho * n) (band-limited cubic interpolation of 8x oversampled, mirror-extended window)."""
    xu = resample_poly(np.concatenate([x[::-1], x, x[::-1]]), UP, 1)
    t = (N + t0 + rho * np.arange(N)) * UP
    i = np.floor(t).astype(int)
    a = t - i
    p0, p1, p2, p3 = xu[i - 1], xu[i], xu[i + 1], xu[i + 2]
    return p1 + 0.5 * a * (p2 - p0 + a * (2 * p0 - 5 * p1 + 4 * p2 - p3 + a * (3 * (p1 - p2) + p3 - p0)))


def _wfun(f):
    f = np.asarray(f, dtype=float)
    return np.clip((f - F_LO) / (F_HI - F_LO), 0.0, 1.0) * np.clip((F_T2 - f) / (F_T2 - F_T1), 0.0, 1.0)


def _gain(f, rho, ex):
    g = np.interp(np.log(np.maximum(f, G_F[0])), np.log(G_F), G_E) + ex
    return rho ** (0.5 * g)


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    rho0 = float(to_cond["rpm"]) / float(from_cond["rpm"])
    f = np.fft.rfftfreq(N, 1.0 / FS)
    Y = np.empty((n, len(f)), dtype=complex)
    rho = np.empty(n)
    for r in range(n):
        rng = _rng(X[r].astype(np.float32), seed)
        rho[r] = rho0 * (1.0 + SLIP_JIT * rng.standard_normal())
        ex = GAIN_JIT * rng.standard_normal()
        span = rho[r] * (N - 1)
        t0 = rng.uniform(0.0, N - 1 - span) if span < N - 1 else -0.5 * (span - (N - 1))
        Y[r] = np.fft.rfft(_warp(X[r], rho[r], t0)) * _gain(f, rho0, ex)
    # kinematic region (below F_LO): stays warped (frequencies scale with speed)
    acc = np.fft.irfft(Y * (f < F_LO), n=N, axis=1)
    # structural region: sub-band SSB shift back to the original carrier frequency (envelope kept)
    tt = np.arange(N) / FS
    edges = np.arange(F_LO, FS / 2 + BW, BW)
    for lo in edges:
        m = (f >= lo) & (f < lo + BW)
        if not m.any():
            continue
        Z = np.zeros((n, N), dtype=complex)
        Z[:, :len(f)] = Y * (2.0 * m)
        z = np.fft.ifft(Z, axis=1)
        c = lo + 0.5 * BW
        df = (1.0 / rho - 1.0) * c * _wfun(c)
        acc += np.real(z * np.exp(2j * np.pi * np.outer(df, tt)))
    return acc.astype(np.float32)
