"""Test whether deterministic cuDNN and cuBLAS kernels make CNN training repeatable.

Trains ERM on PU 5C twice with seed 8 and twice with seed 9 and prints, for each pair, the accuracy, the share
of identical predictions, the largest absolute difference of the softmax outputs and the time per run. After this
test, all later training (HUST confirmation, GenAug-tuned, DG re-runs) used deterministic kernels, which makes
seeds paired across methods (Section IV-C of the paper).

Usage:
    python scripts/determinism_check.py

Reads:  SHIFTSIM_DATA/dgfd/load{6,7,8}_train.npy, load9_test.npy, simulators/5C_c1/check.py
Writes: nothing; the printed output is stored in results/summaries/determinism_check.txt
"""
import os
# cuBLAS needs a fixed workspace size for deterministic results; it must be set before torch starts CUDA
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# warn_only: adaptive max pooling has no deterministic backward kernel
torch.use_deterministic_algorithms(True, warn_only=True)
ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g84", ROOT / "scripts" / "pu_tsm_mix.py")
g84 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g84)
g81, HID, TASKS = g84.g81, g84.HID, g84.TASKS
t = "5C"; src, tgt = TASKS[t]
y, yt = np.arange(9600) // 800, np.arange(2400) // 200
chk = g81.chk_module(t)
Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
for s in (8, 9):
    P = []
    for r in range(2):
        t0 = time.time(); _, p = g81.train(chk, Xs, [y] * 3, {"test": Xt}, s); P.append(p["test"])
        print(f"seed {s} run {r}: acc {(p['test'].argmax(1) == yt).mean():.4f} ({time.time() - t0:.0f} s)", flush=True)
    print(f"seed {s}: identical predictions {(P[0].argmax(1) == P[1].argmax(1)).mean():.4f}, max |dp| {np.abs(P[0] - P[1]).max():.2e}", flush=True)
