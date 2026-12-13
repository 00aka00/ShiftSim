"""HUST confirmation: test of ShiftSim on HUSTbearing tasks 17C (65/70/75 -> 80 Hz) and 20C
(70/75/80 -> 65 Hz), where only the speed changes.

The tests were fixed in protocols/hust_confirmation.md before any HUST simulator was written. `make` creates the agent folders. `run` trains on
seeds 8-15: ERM, Resample (`g1`), GenAug (`g2`), GenAug x2 (`g2x2`), TSM-mix (`hmix`), TSM-mix + GenAug (`hcombo`),
ShiftSim (`mix`), ShiftSim + GenAug (`combo`) and, on 17C, the sensitivity set with h1 (`mixS1`, `comboS1`); each
simulator alone on seeds 8-10. Training is the PU recipe (train() of pu_set_a_single_vs_mix.py, 5000 iterations)
with 9 classes and deterministic cuDNN (see determinism_check.py), so seeds are paired across arms. The baselines
reuse the PU functions of pu_baselines.py and pu_tsm_mix.py; GenAug's spectral tilt uses this rig's sampling rate
(25.6 kHz) instead of 64 kHz. `analyse` gives the primary tests P1-P4 with Holm correction (Table III) and the HUST
columns of Table II. Running `make` on the released folders overwrites the recorded TASK.md and check.py.

Protocol: protocols/hust_confirmation.md (hypotheses P1-P4)
Agent isolation while the simulators were written: audit/isolation/isolate_hust.py

Usage:
    python scripts/hust_confirmation.py make          # agent folders of the main sets (TASK.md, check.py, src/)
    python scripts/hust_confirmation.py run [task]    # all planned trainings; skips finished runs
    python scripts/hust_confirmation.py verify        # repeat two runs; must equal the stored ones bit for bit
    python scripts/hust_confirmation.py analyse

Reads:  SHIFTSIM_DATA/hust/, simulators/{17C,20C}_h*/
Writes: results/predictions/{17C,20C}_<arm>_s<seed>.npz
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU_PYTHON  # noqa: E402
HID = DATA / "hust"
OUT = ROOT / "simulators"
PROBS = ROOT / "results" / "predictions"
GPY = GPU_PYTHON
FS, N, NCLS = 25600.0, 3200, 9
TASKS = {"17C": ([65, 70, 75], 80), "20C": ([70, 75, 80], 65)}
# main sets; h1 was excluded and replaced by h9 (addendum 1 of the protocol)
AGENTS = {"17C": ["h2", "h3", "h4", "h9"], "20C": ["h5", "h6", "h7", "h8"]}
SENS = {"17C": ["h2", "h3", "h4", "h1"]}                                       # sensitivity set: h1 instead of h9
COND = {f: {"set_hz": f, "rpm": round(59.4 * f, 1)} for f in (65, 70, 75, 80)}   # rpm: nominal shaft speed
BASE = {"17C": 65, "20C": 69}                                                       # ERM accuracy (%) in TASK.md
SEEDS = range(8, 16)
CLASSES = ["healthy", "inner_medium", "inner_severe", "outer_medium", "outer_severe", "ball_medium", "ball_severe",
           "combo_medium", "combo_severe"]

# Text of TASK.md, the task given to each HUST agent; kept as the agents saw it.
TASK = """# Task: write a physics SIMULATOR of a working-condition change for bearing vibration

## The system
HUSTbearing test rig (Huazhong University of Science and Technology): a Spectra-Quest mechanical fault simulator -
speed controller, motor, shaft, an acceleration sensor, the test bearing, data acquisition board. Test bearing type
ER-16K deep-groove ball bearing: 9 balls, ball diameter 7.94 mm, pitch diameter 38.52 mm, contact angle 0.
Vibration (one accelerometer channel) sampled at 25.6 kHz; windows of 3200 samples (0.125 s).
The working condition is the motor's SET frequency (Hz); the load is constant. The shaft rotation frequency is
f_r = about 0.99 x set frequency (2-pole motor, ~1 % slip). Shaft-rate multiples of the fault frequencies:
outer race (BPFO) 3.57 f_r, inner race (BPFI) 5.43 f_r, ball spin (BSF) 2.32 f_r, cage (FTF) 0.40 f_r.
Inner-race faults are amplitude-modulated at f_r; outer-race faults are fixed in place; ball faults modulate at the
cage rate. Impacts excite structural resonances whose frequencies do NOT move with speed, while the impact
repetition rate does.

## Classes (9; label of row i = i // 800)
{classes}
Fault sizes: inner/outer race 0.15 mm (medium), 0.3 mm (severe); ball 0.25 mm (medium), 0.5 mm (severe);
"combo" = inner AND outer race fault. All speeds of one health state come from the same bearing.

## Working conditions (domains)
{domains}
Your data: the {src} domains in `src/` (`f<hz>_train.npy`, float32 7200 x 3200, 800 windows per class).
Windows of one class and domain come from ONE 10.2 s recording and overlap, so neighbouring rows are near-duplicates.
The UNSEEN target domain is {tgt}; nobody gives you its data. Do not search for or read any other file.

## Why a simulator
A classifier (the benchmark's 1D-CNN, 43.5 k parameters, trained with its standard recipe) will be trained on the
real source windows PLUS your simulated copies of them as they would look under the target condition, and then
tested on real target windows. Today that CNN reaches only ~{base} % on this task because it never sees the target
condition. Your job: make the simulated windows look like real {tgt} windows of the SAME class, using physics of
what changes with the condition (impact repetition rate, modulation rates, amplitudes/energy, signal-to-noise,
transmission/resonance behaviour, slip ...) and what does not. Keep the class information intact.

## Deliverables (in this folder)
1. `shift.py` defining `transform(X, from_cond, to_cond, seed) -> numpy array (n, 3200) float32`.
   X: raw windows (n, 3200) of ONE source domain; from_cond / to_cond: dicts with keys set_hz (motor set frequency)
   and rpm (nominal shaft speed, 59.4 x set_hz).
   Rules: numpy, scipy, math only; each output window depends only on its input window, the conditions and the seed
   (randomness allowed, deterministic given seed); no data files, no fitted models; embedded constants allowed
   (keep them few; at most 500 numeric literals). Must handle any from_cond -> to_cond pair, not only yours.
2. `NOTES.md`, 5-25 lines: the physics you simulate, what you fitted to source data (if anything), how you checked it.

## What you may do
Run Python (`"{gpy}"`, numpy/scipy/pandas/scikit-learn/torch). `"{gpy}" check.py` validates shift.py.
`"{gpy}" check.py cnn --hold <hz> [--iters 1500]` trains the benchmark CNN on the other source domains, once without
and once with their transformed copies toward that domain's condition, and prints the accuracy on it (leave-one-
domain-out check of your simulator for the condition changes that exist among your sources). The GPU and RAM are
shared with other jobs: use mmap loads and run one training job at a time; on a CUDA out-of-memory error wait and retry.
"""


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def check_src():
    """check.py for HUST: the PU check.py of pu_agents_set_a.py with 9 classes, 7200 rows per condition and
    set_hz/rpm conditions."""
    g80 = _load("g80", "scripts/pu_agents_set_a.py")
    c = g80.CHECK
    rep = [("def __init__(self, num_classes=12):", "def __init__(self, num_classes=9):"),
           ("model = CNN_1D(12).to(DEV)", "model = CNN_1D(9).to(DEV)"),
           ("load_src = lambda k: np.load(HERE / \"src\" / f\"load{k}_train.npy\", mmap_mode=\"r\")",
            "load_src = lambda k: np.load(HERE / \"src\" / f\"f{k}_train.npy\", mmap_mode=\"r\")"),
           ("y = np.arange(9600) // 800", "y = np.arange(7200) // 800"),
           ("print(f\"held-out load{hold}", "print(f\"held-out {hold} Hz"),
           ("dict(rpm=900, torque_nm=0.7, force_n=400)", "dict(set_hz=50, rpm=2970.0)")]
    for a, b in rep:
        assert c.count(a) == 1, a
        c = c.replace(a, b)
    return c


def make():
    chk = check_src()
    for t, (src, tgt) in TASKS.items():
        for h in AGENTS[t]:
            d = OUT / f"{t}_{h}"; (d / "src").mkdir(parents=True, exist_ok=True)
            for k in src:
                dst = d / "src" / f"f{k}_train.npy"
                if not dst.exists():
                    os.link(HID / f"f{k}_train.npy", dst)
            desc = lambda k: f"{k} Hz: motor set frequency {k} Hz (shaft about {0.99 * k:.1f} Hz), constant load, cond {COND[k]}"
            doms = "\n".join(f"- {desc(k)}" + ("   <- UNSEEN target" if k == tgt else "   (source, you have it)") for k in COND)
            (d / "TASK.md").write_text(TASK.format(classes="\n".join(f"{i}. {c}" for i, c in enumerate(CLASSES)), domains=doms,
                                                   src=", ".join(f"{k} Hz" for k in src), tgt=f"{tgt} Hz", base=BASE[t], gpy=GPY),
                                       encoding="utf-8")
            (d / "check.py").write_text(chk.replace("__COND__", repr({k: COND[k] for k in src})), encoding="utf-8")
            print(d.name)


# ---------------------------------------------------------------- training
def det():
    """Deterministic cuDNN and cuBLAS kernels: a run repeats bit for bit, so seeds are paired across arms."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    # warn_only: adaptive max pooling has no deterministic backward kernel
    torch.use_deterministic_algorithms(True, warn_only=True)


def chk_module(t):
    """check.py of the first agent of the task's main set; provides the CNN, the scaling and apply()."""
    return _load(f"chk_{t}", f"simulators/{t}_{AGENTS[t][0]}/check.py")


def generic(X, seed):
    """GenAug as in pu_baselines.generic(), with this rig's sampling rate."""
    g82 = _load("g82", "scripts/pu_baselines.py")
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(N, 1 / FS); f[0] = f[1]
    out = np.empty((len(X), N), np.float32)
    for i, x in enumerate(np.asarray(X, dtype=np.float64)):
        r = np.exp(rng.uniform(np.log(0.6), -np.log(0.6)))
        y = g82.stretch(x, r, rng.uniform(0, N))
        y = np.fft.irfft(np.fft.rfft(y) * (f / 1000.0) ** rng.uniform(-0.5, 0.5), N)
        snr = rng.uniform(5, 30)
        y = y + rng.standard_normal(N) * y.std() * 10 ** (-snr / 20)
        out[i] = y
    return out


def mix(chk, t, Xs, agents):
    """ShiftSim copies: source window n is transformed by simulator n mod K of the given agents."""
    src, tgt = TASKS[t]
    sims = {h: chk.shift_module(OUT / f"{t}_{h}" / "shift.py") for h in agents}
    T = []
    for X, k in zip(Xs, src):
        Y = np.empty_like(X); n = np.arange(len(X)) % len(agents)
        for i, h in enumerate(agents):
            Y[n == i] = chk.apply(sims[h], X[n == i], COND[k], COND[tgt], 0)
        T.append(Y)
    return T


def train(chk, Xs, ys, Xt, seed, iters=5000, lr=0.005, bs=256):
    """train() of pu_set_a_single_vs_mix.py with NCLS classes; returns the softmax outputs on Xt."""
    import math
    import torch
    import torch.nn.functional as F
    DEV = chk.DEV
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.cat([torch.from_numpy(chk.mm(x)).to(DEV) for x in Xs]); y = torch.from_numpy(np.concatenate(ys)).long().to(DEV)
    model = chk.CNN_1D(NCLS).to(DEV); g = torch.Generator(); g.manual_seed(seed)
    perm, pos = torch.randperm(len(X), generator=g), 0
    for i in range(1, iters + 1):
        model.train(); LR = lr / math.pow(1 + 10 * (i - 1) / iters, 0.75)
        opt = torch.optim.Adam([{"params": model.sharedNet.parameters()}, {"params": model.cls_fc.parameters(), "lr": LR}],
                               lr=LR / 10, weight_decay=5e-4)
        if pos + bs > len(X):
            perm, pos = torch.randperm(len(X), generator=g), 0
        idx = perm[pos:pos + bs].to(DEV); pos += bs
        opt.zero_grad(); F.cross_entropy(model(X[idx]), y[idx]).backward(); opt.step()
    del X
    model.eval()
    with torch.no_grad():
        Et = torch.from_numpy(chk.mm(Xt)).to(DEV)
        P = torch.cat([F.softmax(model(Et[j:j + 512]), 1) for j in range(0, len(Et), 512)]).cpu().numpy()
    del Et; torch.cuda.empty_cache()
    return P


def go(chk, name, t, s, Xs, T, Xt):
    """As pu_tsm_mix.go(): train one arm and seed and store the softmax outputs; skips finished runs and retries
    after CUDA out-of-memory errors."""
    f = PROBS / f"{t}_{name}_s{s}.npz"
    if f.exists():
        return
    import ctypes
    import torch
    g84 = _load("g84", "scripts/pu_tsm_mix.py")
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    while g84.mem_gb()[0] < 4 or g84.mem_gb()[1] < 10:
        print(f"waiting for memory: {g84.mem_gb()}", flush=True); time.sleep(120)
    y = np.arange(7200) // 800; yt = np.arange(1800) // 200
    P = None
    for attempt in range(60):
        t0 = time.time()
        try:
            P = train(chk, Xs + T, [y] * (len(Xs) + len(T)), Xt, s)
        except torch.cuda.OutOfMemoryError:
            print(f"{t} {name} seed {s}: out of memory, retry {attempt + 1}", flush=True)
        if P is not None:
            break
        torch.cuda.empty_cache(); time.sleep(60)
    assert P is not None
    np.savez_compressed(f, test=P.astype(np.float16))
    print(f"{t} {name} seed {s}: done ({time.time() - t0:.0f} s)", flush=True)      # accuracy only in analyse


def run():
    det()
    g82 = _load("g82", "scripts/pu_baselines.py"); g84 = _load("g84", "scripts/pu_tsm_mix.py")
    PROBS.mkdir(exist_ok=True)
    only = sys.argv[2:]                                  # optional: one task per process, two processes per GPU
    for t, (src, tgt) in TASKS.items():
        if only and t not in only:
            continue
        chk = chk_module(t)
        Xs = [np.array(np.load(HID / f"f{k}_train.npy", mmap_mode="r")) for k in src]
        Xt = np.array(np.load(HID / f"f{tgt}_test.npy", mmap_mode="r"))
        have = [h for h in AGENTS[t] if (OUT / f"{t}_{h}" / "shift.py").exists()]
        print(t, "simulators:", have, flush=True)
        G = [generic(X, 1000 + j) for j, X in enumerate(Xs)]
        G2 = [generic(X, 2000 + j) for j, X in enumerate(Xs)]
        H = [g84.hmix(X, COND[k], COND[tgt]) for X, k in zip(Xs, src)]
        M = mix(chk, t, Xs, have)
        arms = {"erm": [], "g1": [g82.naive(X, COND[k], COND[tgt]) for X, k in zip(Xs, src)], "g2": G, "g2x2": G + G2,
                "hmix": H, "hcombo": H + G, "mix": M, "combo": M + G}
        for name, T in arms.items():
            for s in SEEDS:
                go(chk, name, t, s, Xs, T, Xt)
        del arms, M, H, G, G2
        # sensitivity set: ShiftSim and ShiftSim + GenAug with h1 instead of h9
        if t in SENS:
            M1 = mix(chk, t, Xs, SENS[t]); G = [generic(X, 1000 + j) for j, X in enumerate(Xs)]
            for s in SEEDS:
                go(chk, "mixS1", t, s, Xs, M1, Xt)
            for s in SEEDS:
                go(chk, "comboS1", t, s, Xs, M1 + G, Xt)
            del M1, G
            have = have + ["h1"]
        for h in have:
            T = mix(chk, t, Xs, [h])
            for s in (8, 9, 10):
                go(chk, h, t, s, Xs, T, Xt)


def verify():
    """Re-run 17C ERM seed 8 and 17C ShiftSim seed 9, as the protocol requires; the predictions must equal the
    stored ones bit for bit."""
    det()
    for t, name, s in (("17C", "erm", 8), ("17C", "mix", 9)):
        src, tgt = TASKS[t]; chk = chk_module(t)
        Xs = [np.array(np.load(HID / f"f{k}_train.npy", mmap_mode="r")) for k in src]
        Xt = np.array(np.load(HID / f"f{tgt}_test.npy", mmap_mode="r"))
        T = [] if name == "erm" else mix(chk, t, Xs, AGENTS[t])
        y = np.arange(7200) // 800
        P = train(chk, Xs + T, [y] * (len(Xs) + len(T)), Xt, s).astype(np.float16)
        Q = np.load(PROBS / f"{t}_{name}_s{s}.npz")["test"]
        print(f"verify {t} {name} seed {s}: identical argmax {(P.argmax(1) == Q.argmax(1)).mean():.4f}, bit-identical {np.array_equal(P, Q)}", flush=True)


def analyse():
    from scipy import stats
    yt = np.arange(1800) // 200
    a = lambda t, n, ss=SEEDS: 100 * np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in ss])
    names = ("erm", "g1", "g2", "g2x2", "hmix", "hcombo", "mix", "combo")
    prim = []
    for t in TASKS:
        A = {n: a(t, n) for n in names}
        print(f"== {t}")
        for n, v in A.items():
            print(f"{n:7s} mean {v.mean():5.1f} sd {v.std(ddof=1):4.1f} {v.round(1)}")
        for p, q in (("mix", "erm"), ("combo", "g2x2"), ("mix", "hmix"), ("mix", "g1"), ("mix", "g2"), ("combo", "hcombo")):
            d = A[p] - A[q]
            pp = stats.ttest_rel(A[p], A[q], alternative="greater").pvalue
            pw = stats.ttest_ind(A[p], A[q], equal_var=False, alternative="greater").pvalue
            print(f"{p} - {q}: {d.mean():+.1f}, wins {int((d > 0).sum())}/8, paired t p={pp:.4f}, Welch p={pw:.4f}")
            if (p, q) in (("mix", "erm"), ("combo", "g2x2")):
                prim.append((f"{t} {p}>{q}", pp))
        print("singles", {h: round(float(a(t, h, (8, 9, 10)).mean()), 1) for h in AGENTS[t] + SENS.get(t, [])[-1:] if (PROBS / f"{t}_{h}_s8.npz").exists()})
        if t in SENS:
            for n, q in (("mixS1", "erm"), ("comboS1", "g2x2")):
                v = a(t, n); d = v - A[q]
                print(f"sensitivity {n} mean {v.mean():.1f} - {q}: {d.mean():+.1f}, wins {int((d > 0).sum())}/8, paired t p={stats.ttest_rel(v, A[q], alternative='greater').pvalue:.4f}")
    # Holm over the four primary tests (one-sided paired t)
    order = sorted(prim, key=lambda x: x[1]); m = len(order); ok = True
    for i, (lab, p) in enumerate(order):
        thr = 0.05 / (m - i); ok = ok and p < thr
        print(f"Holm {lab}: p={p:.4f} threshold {thr:.4f} -> {'met' if ok else 'not met'}")


if __name__ == "__main__":
    {"make": make, "run": run, "verify": verify, "analyse": analyse}[sys.argv[1]]()
