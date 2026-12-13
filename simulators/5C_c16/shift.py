"""Physics simulator of a working-condition change for PU bearing vibration (see NOTES.md)."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d

FS = 64000.0
# median (over bearings) level change in dB for a force increase 400 -> 1000 N, every 200 Hz from 0 Hz
# (low modes get more energy, the 3.2k and 5.7k modes stiffen: seen as dipoles around them)
FORCE_DB = np.array([-0.1, -0.4, -0.4, 0.3, 2.5, 2.7, 3.0, 2.5, 1.9, 1.6, 1.7, 0.7, -2.0, -3.3, -3.8, -3.0, -0.6,
                     3.4, 2.6, 1.2, 1.1, 0.6, -0.1, -0.5, 0.3, 0.3, -0.2, -0.5, -0.5, 1.7, 4.1, 3.3, 2.4, 1.8, 1.1,
                     0.7, 0.5, 0.9, 2.3, 4.3, 4.2, 1.9, 1.0, 0.5, -0.9, -1.5, -1.8, -1.5, -0.1, -0.3, -1.1, -1.4,
                     -1.0, -1.3, -1.2, -0.3, -0.2, -0.2, -0.2, 0.6, 1.3, 0.6, 0.3, 0.8, 0.8, 0.3])
FORCE_F = 200.0 * np.arange(len(FORCE_DB))
MODES = np.array([0.0, 400.0, 700.0, 1300.0, 2200.0, 3300.0, 4500.0, 5900.0, 6900.0, 7800.0, 8700.0, 9900.0, 11500.0])
F_STRUCT, F_NOISE = 12500.0, 14000.0      # above: only DAQ/drive noise, which does not depend on the bearing load


def _rng(x, seed):
    h = int(np.frombuffer(np.ascontiguousarray(x, dtype=np.float32).tobytes(), dtype=np.uint32).astype(np.uint64).sum())
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, h & 0xFFFFFFFF])


def _despike(x):
    """Split single-sample drive/EMI spikes (not speed dependent in amplitude) from the mechanical vibration."""
    pred = x.copy()
    pred[2:-2] = (4.0 * (x[1:-3] + x[3:-1]) - x[:-4] - x[4:]) / 6.0
    d = x - pred
    a = np.abs(d)
    s = np.median(a) / 0.6745 + 1e-12
    pk = a > 6.0 * s
    for k in (1, 2):
        pk[k:] &= a[k:] >= a[:-k]
        pk[:-k] &= a[:-k] >= a[k:]
    sp = np.where(pk, d, 0.0)
    return x - sp, sp


def _warp(n, e, r, p, rng):
    """Map output time -> input time. Mean stretch is r (shaft angle conserved) but the extra time goes into the
    quiet parts between impacts; ring-downs (structural) keep their own duration."""
    med = np.median(e) + 1e-12
    w = 1.0 / (1.0 + (e / (1.6 * med)) ** (2.0 * p))
    w = w / gaussian_filter1d(w, 320.0, mode="nearest")
    s = np.clip(1.0 + (r - 1.0) * w, 0.25, 4.0)
    s *= r / s.mean()
    T = np.concatenate([[0.0], np.cumsum(s)])             # output time of each input sample
    t0 = rng.uniform(0.0, max(T[-1] - n, 0.0))
    return np.interp(t0 + np.arange(n), T, np.arange(len(T)))


def _wsola(v, tau, L=128, T=72, S=40):
    """Pitch-preserving overlap-add along tau; consecutive grains are copied contiguously unless drift > T."""
    n, H = len(tau), L // 2
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(L) + 0.5) / L)
    pad = L + S + 2 * T
    vp = np.pad(v, pad, mode="reflect")
    out = np.zeros(n + 2 * L)
    pos, hi = None, len(vp) - L - 1
    for k in range(n // H + 2):
        want = tau[min(max(k * H - H, 0) + H, n - 1)] + pad - H
        if pos is None:
            cur = int(want)
        else:
            cur = pos + H
            dr = cur - want
            if abs(dr) > T:
                c = int(round(want + math.copysign(0.4 * T, -dr)))
                c = min(max(c, S), hi - S)
                ref = vp[min(cur, hi):min(cur, hi) + L]
                seg = vp[c - S:c + S + L]
                cc = np.correlate(seg, ref, mode="valid")
                cs = np.concatenate([[0.0], np.cumsum(seg * seg)])
                cc = cc / np.sqrt(cs[L:] - cs[:-L] + 1e-12)
                cur = c - S + int(np.argmax(cc))
        cur = min(max(cur, 0), hi)
        out[k * H:k * H + L] += win * vp[cur:cur + L]
        pos = cur
    return out[H:H + n]


def _copy_spikes(sp, tau, r, rng):
    """Electrical spikes: constant rate per second and 4-sample carrier raster, burst pattern stretched with the
    electrical angle. Hard copy of 64-sample cells, offsets multiples of 4 samples."""
    n, C = len(tau), 64
    out = np.zeros(n)
    for a in range(0, n, C):
        q = int(round((tau[a] - a) / 4.0)) * 4 + a
        idx = (q + np.arange(C)) % len(sp)
        m = min(C, n - a)
        out[a:a + m] = sp[idx[:m]] * (2 * rng.integers(0, 2) - 1)   # spikes are sign symmetric; avoids echo ripple
    return out


def _one(x, fc, tc, seed):
    n = len(x)
    rng = _rng(x, seed)
    x = x.astype(np.float64)
    dc = x.mean()
    r = float(fc["rpm"]) / float(tc["rpm"])
    lr = math.log(r)
    lf = math.log(float(tc["force_n"]) / float(fc["force_n"])) / math.log(2.5)
    lt = math.log(float(tc["torque_nm"]) / float(fc["torque_nm"])) / math.log(7.0)
    q = abs(lr) / math.log(5.0 / 3.0)                      # size of speed change, 1 for 1500 <-> 900 rpm
    f = np.fft.rfftfreq(n, 1.0 / FS)

    v, sp = _despike(x - dc)
    P = np.abs(np.fft.rfft(v)) ** 2 / n
    floor = P[(f > 15000.0) & (f < 28000.0)].mean()        # white DAQ floor

    # ---- spectrum: force response, speed-dependent excitation level and bandwidth, unknown path change
    g = lf * np.interp(f, FORCE_F, FORCE_DB)
    tilt = rng.uniform(0.0, 1.4)
    g = g - 20.0 * math.log10(r) * tilt * f / (f + 5000.0)  # slower roll-over -> longer contact -> less HF
    sig = math.sqrt((2.2 * q) ** 2 + (1.2 * lf) ** 2 + (0.4 * lt) ** 2)
    g = g + np.interp(f, MODES, sig * rng.standard_normal(len(MODES)))
    blend = np.clip((F_NOISE - f) / (F_NOISE - F_STRUCT), 0.0, 1.0)
    G = 10.0 ** (g * blend / 20.0)
    level = r ** -rng.uniform(0.5, 1.2)                    # rolling-noise amplitude ~ speed^b
    V = np.fft.rfft(v)
    v = np.fft.irfft(V * G * (blend * level + (1.0 - blend)), n)

    # ---- impacts grow faster with speed than the rolling background; time base stretched in shaft angle
    a_imp = rng.uniform(-0.1, 0.5)
    e = np.sqrt(gaussian_filter1d(v * v, 24.0, mode="nearest"))
    m = e ** 2 / (e ** 2 + (2.5 * np.median(e) + 1e-12) ** 2)
    v = v * np.exp(-a_imp * lr * m)
    if q > 0.01:
        rr = r * (1.0 + 0.005 * rng.standard_normal())     # slip
        es = np.sqrt(gaussian_filter1d(v * v, 40.0, mode="nearest"))
        tau = _warp(n, es, rr, rng.uniform(0.3, 1.3), rng)
        if tau[-1] >= n:
            tau = tau % n
        if rr > 1.0:
            v = _wsola(v, tau)
        else:                                              # speeding up: not enough revolutions, loop the window
            ext = np.concatenate([v, v, v])
            tau = np.arange(n) / rr + rng.integers(0, n // 2)
            v = _wsola(ext, np.minimum(tau, 3 * n - 1))
        sp = _copy_spikes(sp, tau, r, rng)

    # ---- constant noise floor restored where the mechanical gain removed it
    miss = np.clip(1.0 - (G * level) ** 2, 0.0, 1.0) * blend ** 2
    N = np.fft.rfft(rng.standard_normal(n)) * np.sqrt(floor * miss)
    return v + np.fft.irfft(N, n) + sp + dc


def transform(X, from_cond, to_cond, seed):
    X = np.asarray(X, dtype=np.float32)
    Y = np.stack([_one(x, from_cond, to_cond, seed) for x in X]) if len(X) else X
    return np.nan_to_num(Y).astype(np.float32)
