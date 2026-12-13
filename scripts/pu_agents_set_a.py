"""PU set A: create the task folders of the LLM agents c1-c4 and run the first evaluation of each simulator.

`make` gives each agent a folder simulators/<task>_<agent>/ (tasks 5C and 7C) with TASK.md (the task text below),
check.py (the source-only self-check below) and links to its source-condition training files. The agent then writes
shift.py, a small physics simulator of the operating-condition change. `eval` trains the benchmark CNN on the real
source windows plus one simulated target-condition copy per source condition (seeds 8-10) and tests it on the real
target windows. These are the first single-simulator results; the set-A numbers in the paper come from
pu_set_a_single_vs_mix.py and pu_baselines.py. Running `make` on the released folders overwrites the recorded
TASK.md and check.py.

Protocol: protocols/pu_set_a.md (hypotheses R1-R3)

Usage:
    python scripts/pu_agents_set_a.py make               # TASK.md, check.py and src/ for 5C and 7C, agents c1-c4
    python scripts/pu_agents_set_a.py eval [folder,...]  # train and test, e.g. eval 5C_c1,7C_c2

Reads:  SHIFTSIM_DATA/dgfd/, simulators/{5C,7C}_c{1,2,3,4}/shift.py
Writes: simulators/{5C,7C}_c{1,2,3,4}/ (make); results/pu_set_a_first_eval.csv (eval)
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


p65 = _load("p65", "scripts/prepare_pu.py")
HID = p65.HID
TASKS = {t: p65.TASKS[t] for t in ("5C", "7C")}
COND = {6: dict(rpm=1500, torque_nm=0.1, force_n=1000), 7: dict(rpm=1500, torque_nm=0.7, force_n=400),
        8: dict(rpm=1500, torque_nm=0.7, force_n=1000), 9: dict(rpm=900, torque_nm=0.7, force_n=1000)}
CLASSES = ["IR_EDM_L1", "OR_EDM_L1", "OR_drill_L1", "IR_engrave_L1", "OR_engrave_L1", "IR_pitting_L1",
           "OR_pitting_L1", "OR_drill_L2", "IR_engrave_L2", "OR_engrave_L2", "IR_pitting_L2", "OR_pitting_L2"]


def desc(k):
    c = COND[k]
    return f"{c['rpm']} rpm, {c['torque_nm']} Nm, {c['force_n']} N"


OUT = ROOT / "simulators"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU_PYTHON  # noqa: E402
GPY = GPU_PYTHON
CHAINS = ["c1", "c2", "c3", "c4"]

# Text of TASK.md, the task given to each agent; kept as the agents saw it.
TASK = """# Task: write a physics SIMULATOR of a working-condition change for bearing vibration

## The system
Paderborn University (PU) bearing test rig: an electric motor drives a shaft through a torque-measuring shaft;
the test bearing (deep-groove ball bearing type 6203: 8 balls, ball diameter 6.75 mm, pitch diameter 28.55 mm,
contact angle 0) sits in a test module, a load motor sets the torque and a spring/screw sets the radial force.
Vibration is measured by an accelerometer on the bearing module, sampled at 64 kHz; windows of 3200 samples.
Shaft-rate multiples of the fault frequencies (f_r = rpm / 60): outer race (BPFO) 3.05 f_r, inner race (BPFI)
4.95 f_r, ball spin (BSF) 2.00 f_r, cage (FTF) 0.38 f_r. Inner-race faults are amplitude-modulated at f_r;
outer-race faults are fixed in place. Impacts excite structural resonances (several kHz) whose frequencies do NOT
move with speed, while the repetition rate of the impacts does.

## Classes (12, all faulty; label of row i = i // 800)
{classes}

## Working conditions (domains)
{domains}
Your data: the {src} domains in `src/` (`load<k>_train.npy`, float32 9600 x 3200, 800 windows per class).
The UNSEEN target domain is {tgt} ({tgt_desc}); nobody gives you its data. Do not search for or read any other file.

## Why a simulator
A classifier (the benchmark's 1D-CNN, 43.5 k parameters, trained with its standard recipe) will be trained on the
real source windows PLUS your simulated copies of them as they would look under the target condition, and then
tested on real target windows. Today that CNN reaches only ~{base} % on this task because it never sees the target
condition. Your job: make the simulated windows look like real {tgt} windows of the SAME class, using physics of
what changes with the condition (impact repetition rate, modulation rates, amplitudes/energy, signal-to-noise,
transmission/resonance behaviour, slip ...) and what does not. Keep the class information intact.

## Deliverables (in this folder)
1. `shift.py` defining `transform(X, from_cond, to_cond, seed) -> numpy array (n, 3200) float32`.
   X: raw windows (n, 3200) of ONE source domain; from_cond / to_cond: dicts with keys rpm, torque_nm, force_n.
   Rules: numpy, scipy, math only; each output window depends only on its input window, the conditions and the seed
   (randomness allowed, deterministic given seed); no data files, no fitted models; embedded constants allowed
   (keep them few; at most 500 numeric literals). Must handle any from_cond -> to_cond pair, not only yours.
2. `NOTES.md`, 5-25 lines: the physics you simulate, what you fitted to source data (if anything), how you checked it.

## What you may do
Run Python (`"{gpy}"`, numpy/scipy/pandas/scikit-learn/torch). `"{gpy}" check.py` validates shift.py.
`"{gpy}" check.py cnn --hold <k> [--iters 1500]` trains the benchmark CNN on the other source domains, once without
and once with their transformed copies toward load<k>'s condition, and prints the accuracy on load<k> (leave-one-
domain-out check of your simulator for the condition changes that exist among your sources). The GPU and RAM are
shared with other jobs: use mmap loads and run one training job at a time; on a CUDA out-of-memory error wait and retry.
"""

# Source of check.py in each agent folder: format and determinism checks of shift.py, and `cnn --hold k`, a
# leave-one-source-condition-out (LOSO) test with the benchmark CNN. Later scripts import the check.py of a task's
# first agent for the CNN, the min-max scaling and apply(). Kept as the agents saw it.
CHECK = r'''"""Validate shift.py; `cnn --hold k` = leave-one-domain-out test of the simulator with the benchmark CNN."""
import ast, importlib.util, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
COND = __COND__
DEV = "cuda" if torch.cuda.is_available() else "cpu"

class CNN_1D(nn.Module):           # the benchmark's official model (external_dgfd resnet18_1d.py: CNN_1D)
    def __init__(self, num_classes=12):
        super().__init__()
        blk = lambda i, o, k, pool: nn.Sequential(nn.Conv1d(i, o, kernel_size=k, stride=1), nn.BatchNorm1d(o), nn.ReLU(inplace=True), pool)
        self.sharedNet = nn.Sequential(blk(1, 16, 64, nn.MaxPool1d(2, 2)), blk(16, 32, 16, nn.MaxPool1d(2, 2)),
                                       blk(32, 64, 5, nn.MaxPool1d(2, 2)), blk(64, 64, 5, nn.AdaptiveMaxPool1d(4)))
        self.cls_fc = nn.Linear(256, num_classes)
    def forward(self, x):
        return self.cls_fc(self.sharedNet(x.unsqueeze(1)).flatten(1))

def mm(X):
    X = np.asarray(X, dtype=np.float32); mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return (X - mn) / np.maximum(mx - mn, 1e-12)

def shift_module(path):
    sp = importlib.util.spec_from_file_location("agent_shift_%d" % abs(hash(str(path))), path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m

def n_literals(path):
    t = ast.parse(Path(path).read_text(encoding="utf-8"))
    return sum(isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool) for n in ast.walk(t))

def apply(m, X, fc, tc, seed=0, bs=1200):
    out = [np.asarray(m.transform(np.array(X[i:i + bs], dtype=np.float32), dict(fc), dict(tc), seed), dtype=np.float32) for i in range(0, len(X), bs)]
    Y = np.concatenate(out)
    assert Y.shape == (len(X), 3200) and np.isfinite(Y).all(), f"bad output {Y.shape}"
    return Y

def train_cnn(Xs, ys, Xt, yt, iters=5000, seed=8, lr=0.005, bs=256, log=0):
    """Benchmark ERM recipe (Adam, lr/(1+10p)^0.75, backbone at lr/10, wd 5e-4, batch 256, per-row min-max)."""
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.from_numpy(np.concatenate([mm(x) for x in Xs])).to(DEV); y = torch.from_numpy(np.concatenate(ys)).long().to(DEV)
    Xtg = torch.from_numpy(mm(Xt)).to(DEV); ytg = torch.from_numpy(yt).long().to(DEV)
    model = CNN_1D(12).to(DEV); g = torch.Generator(); g.manual_seed(seed)
    perm, pos = torch.randperm(len(X), generator=g), 0
    for i in range(1, iters + 1):
        model.train(); LR = lr / math.pow(1 + 10 * (i - 1) / iters, 0.75)
        opt = torch.optim.Adam([{"params": model.sharedNet.parameters()}, {"params": model.cls_fc.parameters(), "lr": LR}], lr=LR / 10, weight_decay=5e-4)
        if pos + bs > len(X):
            perm, pos = torch.randperm(len(X), generator=g), 0
        idx = perm[pos:pos + bs].to(DEV); pos += bs
        opt.zero_grad(); F.cross_entropy(model(X[idx]), y[idx]).backward(); opt.step()
        if log and i % log == 0:
            print(f"    iter {i}", flush=True)
    model.eval()
    with torch.no_grad():
        pr = torch.cat([model(Xtg[j:j + 512]).argmax(1) for j in range(0, len(Xtg), 512)])
    del X, Xtg
    return float((pr == ytg).float().mean())

load_src = lambda k: np.load(HERE / "src" / f"load{k}_train.npy", mmap_mode="r")

if __name__ == "__main__":
    a = sys.argv[1:]; m = shift_module(HERE / "shift.py"); lit = n_literals(HERE / "shift.py")
    assert lit <= 500, f"{lit} numeric literals > 500"
    if a and a[0] == "cnn":
        hold = int(a[a.index("--hold") + 1]); iters = int(a[a.index("--iters") + 1]) if "--iters" in a else 1500
        ks = [k for k in COND if k != hold]; y = np.arange(9600) // 800
        Xs = [np.array(load_src(k)) for k in ks]; Xh = np.array(load_src(hold))
        T = [apply(m, X, COND[k], COND[hold]) for X, k in zip(Xs, ks)]
        a0 = train_cnn(Xs, [y] * len(Xs), Xh, y, iters=iters)
        a1 = train_cnn(Xs + T, [y] * (2 * len(Xs)), Xh, y, iters=iters)
        print(f"held-out load{hold} {COND[hold]}: CNN without simulator {a0:.4f}   with simulator {a1:.4f}   ({iters} iterations)")
    else:
        ks = list(COND); X = load_src(ks[0])[:240]
        Y1 = apply(m, X, COND[ks[0]], COND[ks[-1]], 0); Y2 = apply(m, X, COND[ks[0]], COND[ks[-1]], 0)
        assert np.array_equal(Y1, Y2), "transform is not deterministic for a fixed seed"
        Y3 = apply(m, X[:1], COND[ks[0]], COND[ks[-1]], 0)
        assert np.allclose(Y3[0], Y1[0], atol=1e-4), "output of a window depends on other windows"
        t0 = time.perf_counter(); apply(m, X, COND[ks[0]], dict(rpm=900, torque_nm=0.7, force_n=400), 1)
        print(f"shift.py OK: numeric literals {lit}, {1e3 * (time.perf_counter() - t0) / len(X):.2f} ms per window, "
              f"input rms {np.sqrt((np.asarray(X) ** 2).mean()):.4f} -> output rms {np.sqrt((Y1 ** 2).mean()):.4f}")
'''


def make():
    base = {"5C": 36, "7C": 50}          # ERM accuracy (%) quoted in TASK.md
    for t, (src, tgt) in TASKS.items():
        for ch in CHAINS:
            d = OUT / f"{t}_{ch}"; (d / "src").mkdir(parents=True, exist_ok=True)
            for k in src:
                dst = d / "src" / f"load{k}_train.npy"
                if not dst.exists():
                    os.link(HID / f"load{k}_train.npy", dst)
            doms = "\n".join(f"- load{k}: {desc(k)}" + ("   <- UNSEEN target" if k == tgt else "   (source, you have it)") for k in COND)
            (d / "TASK.md").write_text(TASK.format(classes="\n".join(f"{i}. {c}" for i, c in enumerate(CLASSES)), domains=doms,
                                                   src=", ".join(f"load{k}" for k in src), tgt=f"load{tgt}", tgt_desc=desc(tgt),
                                                   base=base[t], gpy=GPY), encoding="utf-8")
            (d / "check.py").write_text(CHECK.replace("__COND__", repr({k: COND[k] for k in src})), encoding="utf-8")
            print(d.name)


def evaluate():
    import pandas as pd
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    f = ROOT / "results" / "pu_set_a_first_eval.csv"
    done = set(pd.read_csv(f).apply(lambda r: (r.cell, r.seed), axis=1)) if f.exists() else set()
    for t, (src, tgt) in TASKS.items():
        for ch in CHAINS:
            d = OUT / f"{t}_{ch}"
            if (only and d.name not in only) or not (d / "shift.py").exists():
                continue
            sp = importlib.util.spec_from_file_location(f"chk_{d.name}", d / "check.py")
            chk = importlib.util.module_from_spec(sp); sp.loader.exec_module(chk)
            m = chk.shift_module(d / "shift.py")
            Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
            T = [chk.apply(m, X, COND[k], COND[tgt], 0) for X, k in zip(Xs, src)]
            Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r")); yt = np.arange(2400) // 200; y = np.arange(9600) // 800
            for s in (8, 9, 10):
                if (d.name, s) in done:
                    continue
                t0 = time.time()
                acc = chk.train_cnn(Xs + T, [y] * 6, Xt, yt, seed=s, log=1000)
                row = dict(cell=d.name, task=t, arm="S1 CNN + LLM simulator", seed=s, test_acc=acc, seconds=round(time.time() - t0))
                print(row, flush=True)
                pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)


if __name__ == "__main__":
    {"make": make, "eval": evaluate}[sys.argv[1]]()
