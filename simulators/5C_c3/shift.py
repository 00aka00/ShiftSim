"""Physics simulator of a working-condition change (speed / torque / radial force) for PU bearing vibration.

Model (per window):  x(t) = DC + h(t) (*) e(t)
  h : transmission path from the contact to the accelerometer (structural resonances, fixed in frequency,
      independent of speed), estimated per window as the minimum-phase smoothed spectral envelope
      (cepstral lifter shorter than the fastest fault period, so the fault-line comb stays in e).
  e : excitation = train of fault impacts (repetition and modulation rates proportional to shaft speed)
      + broadband background.
Speed change  : e is time-stretched by r = rpm_from / rpm_to (impact spacing, f_r amplitude modulation,
                cage/ball-spin modulation and impact duration all scale with 1/speed; slip ratio preserved),
                energy per impact kept, background PSD kept, band lost by stretching refilled with background;
                impacts are weakened relative to the background by (rpm_to/rpm_from)^ALPHA_RPM; global
                vibration level scales by (rpm_to/rpm_from)^GAIN_RPM.  h is NOT stretched.
Force change  : larger radial force -> larger load zone, more continuous rolling noise and slightly changed
                contact stiffness: impulsive part scaled by (F_to/F_from)^BETA_F and a smooth transmission
                gain (dB per ln(F_to/F_from)) fitted from load8 vs load7.
Torque change : measured to be negligible between load6 and load8 (<0.5 dB per band) -> ignored.
"""
import math
import numpy as np
from scipy.signal import resample
from scipy.ndimage import binary_dilation, label

FS = 64000.0
EULER = 0.5772156649
BPFI_ORDER = 4.95          # fastest fault order -> sets cepstral lifter length
ALPHA_LO, ALPHA_HI = 0.0, 0.6   # extra impact weakening vs background with lower speed, drawn per window
                                # (Hertz impact force ~ v^1.2 vs rolling noise ~ v^0.6..1.2: uncertain -> randomised)
GAIN_RPM = 1.0             # overall vibration level ~ speed
BETA_F = 0.0               # impulsive-part exponent vs radial force (set from source data, see NOTES.md)
KAPPA = 3.0                # impact threshold: high-band envelope / its median
F_HP = 1500.0              # Hz, band used to detect impacts
SMOOTH = 16                # samples, envelope smoothing
MARGIN = 16                # samples, margin + taper around an impact
EDGE = 48                  # samples, edge cross-fade of the whitened background
LMAX = 192                 # samples, longest piece moved as one rigid impact
# smooth transmission gain vs force: band centres (Hz) and dB per unit ln(F_to/F_from)
F_KNOTS = np.array([250., 750., 1500., 2500., 3500., 4500., 5500., 7000., 9000., 11000., 14000., 18000., 26000.])
F_DB = np.array([-0.8, 0.4, 3.3, -3.4, 1.5, 0.2, -0.2, 3.7, -1.0, -2.3, 0.3, -0.8, -0.7])


def _seed_of(x, seed):
    b = np.frombuffer(np.ascontiguousarray(x, dtype=np.float32).tobytes(), dtype=np.uint32).astype(np.uint64)
    w = (np.arange(b.size, dtype=np.uint64) * np.uint64(2654435761) + np.uint64(97)) % np.uint64(4294967291)
    return int((int((b * w % np.uint64(4294967291)).sum()) + 1000003 * int(seed)) % 4294967291)


def _envelope(X, q0):
    """Minimum-phase smoothed spectral envelope H (complex rfft grid) of each row."""
    N = X.shape[1]
    P = np.abs(np.fft.rfft(X, axis=1)) ** 2
    P = P + 1e-8 * P.mean(1, keepdims=True) + 1e-30
    c = np.fft.irfft(0.5 * (np.log(P) + EULER), n=N, axis=1)   # unbiased log-periodogram
    lift = np.zeros(N)
    lift[0] = 1.0
    n = np.arange(1, q0 + 1)
    lift[1:q0 + 1] = 2.0 * 0.5 * (1 + np.cos(np.pi * n / (q0 + 1)))   # fold (min-phase) + Hann taper
    return np.exp(np.fft.rfft(c * lift, axis=1))


def _force_gain(N, f_from, f_to):
    if f_from <= 0 or f_to <= 0 or f_from == f_to:
        return None
    f = np.fft.rfftfreq(N, 1 / FS)
    db = np.interp(f, F_KNOTS, F_DB) * math.log(f_to / f_from)
    return 10 ** (db / 20)


def _events(X0, rpm_f):
    """Impact-event weight w(t) in [0,1]: high-band envelope above KAPPA x its median, with margins/ramps."""
    n, N = X0.shape
    f = np.fft.rfftfreq(N, 1 / FS)
    Z = np.fft.fft(X0, axis=1)
    fa = np.abs(np.fft.fftfreq(N, 1 / FS))
    Z[:, fa < F_HP] = 0
    Z[:, N // 2 + 1:] = 0
    Z[:, 1:N // 2] *= 2
    env = np.abs(np.fft.ifft(Z, axis=1))
    k = np.ones(SMOOTH) / SMOOTH
    env = np.apply_along_axis(lambda v: np.convolve(np.r_[v[-SMOOTH:], v, v[:SMOOTH]], k, "same")[SMOOTH:-SMOOTH], 1, env)
    m = env > KAPPA * np.median(env, 1, keepdims=True)
    m = binary_dilation(m, structure=np.ones((1, 2 * MARGIN + 1), bool))
    ramp = np.hanning(2 * MARGIN + 1)
    w = np.apply_along_axis(lambda v: np.convolve(v, ramp / ramp.sum(), "same"), 1, m.astype(float))
    return np.clip(w, 0, 1) * m


def transform(X, from_cond, to_cond, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    n, N = X.shape
    rpm_f, rpm_t = float(from_cond["rpm"]), float(to_cond["rpm"])
    F_f, F_t = float(from_cond.get("force_n", 1000)), float(to_cond.get("force_n", 1000))
    r = rpm_f / rpm_t                                          # time-stretch factor of rotation-locked content
    g_f = (F_t / F_f) ** BETA_F
    dc = X.mean(1, keepdims=True)
    X0 = X - dc
    if abs(r - 1) < 1e-6 and abs(g_f - 1) < 1e-9:
        y = X0
    else:
        rngs = [np.random.default_rng(_seed_of(X[i], seed)) for i in range(n)]
        alpha = np.array([g.uniform(ALPHA_LO, ALPHA_HI) for g in rngs])
        g_imp = (rpm_t / rpm_f) ** alpha * g_f
        w = _events(X0, rpm_f)                                 # fault impacts incl. their resonance ringing
        q0 = int(min(400, max(48, 0.5 * FS * 60 / (BPFI_ORDER * rpm_f))))
        Hb = _envelope((1 - w) * X0, q0) * np.sqrt(N / np.maximum(((1 - w) ** 2).sum(1, keepdims=True), 1.0))
        M = int(round(N * r))
        reps = int(math.ceil(2 * N / M)) + 1
        # impact events: copied verbatim (resonances/decay fixed), moved as units to the stretched times
        lab, nl = label(w > 0, structure=np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))
        t = np.broadcast_to(np.arange(N), (n, N))
        st = np.full(nl + 1, N)
        np.minimum.at(st, lab.ravel(), t.ravel())
        sub = lab * (N // LMAX + 1) + (t - st[lab]) // LMAX     # split long clusters into <= LMAX chunks
        sub = np.where(lab > 0, sub, 0).ravel()
        ev = (w * X0)
        e2 = ev.ravel() ** 2 + 1e-30
        nb = int(sub.max()) + 1
        cen = np.bincount(sub, e2 * t.ravel(), nb) / np.maximum(np.bincount(sub, e2, nb), 1e-30)
        rows, cols = np.nonzero(lab)
        pos = (cols + (np.round(cen * r) - np.round(cen))[sub.reshape(n, N)[rows, cols]].astype(int)) % M
        EV = np.zeros((n, M))
        np.add.at(EV, (rows, pos), g_imp[rows] * ev[rows, cols])
        f = np.fft.rfftfreq(N, 1 / FS)
        hp = (f > FS / (2 * r)).astype(float) if r > 1 else None
        y = np.empty((n, N))
        bgE = np.empty((n, N))
        offs = []
        tw = np.ones(N)
        tw[:EDGE] = np.sin(0.5 * np.pi * np.arange(EDGE) / EDGE) ** 2
        tw[-EDGE:] = tw[:EDGE][::-1]
        for i in range(n):
            rng = rngs[i]
            offs.append(int(rng.integers(0, M)))
            noise = rng.standard_normal((2, N)) / math.sqrt(N)       # unit power per rfft bin
            # background: holes under events filled with matching coloured noise, then whitened (source-filter)
            nb_i = np.fft.irfft(np.fft.rfft(noise[0]) * Hb[i], n=N)
            bg = (1 - w[i]) * X0[i] + w[i] * nb_i
            be = np.fft.irfft(np.fft.rfft(bg) / Hb[i], n=N)
            # circular whitening turns the window-edge discontinuity into a spike: cross-fade edges to noise
            s_e = 1.4826 * np.median(np.abs(be))
            bgE[i] = tw * be + np.sqrt(1 - tw ** 2) * s_e * rng.standard_normal(N)
            if hp is not None:
                y[i] = np.fft.irfft(np.fft.rfft(noise[1]) * hp, n=N)   # refill for band emptied by stretch
            else:
                y[i] = 0
        Bs = resample(bgE, M, axis=1) / math.sqrt(r) if M != N else bgE
        Bt = np.tile(Bs, (1, reps))
        Et = np.tile(EV, (1, reps))
        for i in range(n):
            o = offs[i]
            e_row = Bt[i, o:o + N] + y[i]
            y[i] = np.fft.irfft(np.fft.rfft(e_row) * Hb[i], n=N) + Et[i, o:o + N]
    G = _force_gain(N, F_f, F_t)
    if G is not None:
        y = np.fft.irfft(np.fft.rfft(y, axis=1) * G, n=N, axis=1)
    y = y * (rpm_t / rpm_f) ** GAIN_RPM
    return (y + dc).astype(np.float32)
