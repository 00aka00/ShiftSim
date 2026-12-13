"""ERM and ShiftSim on the other accelerometer axes of HUSTbearing (Sections IV-A and V-A).

Same windows, network and training loop as erm_reproduction_hust.py, with axis Y or Z instead of X. ShiftSim uses the
simulators of hust_confirmation.py unchanged; they were written on axis X.

Protocol: protocols/hust_axes.md

Usage:
    python scripts/hust_axes.py erm | shiftsim     # train one arm (3 seeds, 2 tasks, 2 axes), about 45 min
    python scripts/hust_axes.py analyse

Reads:  SHIFTSIM_DATA/hust/<class>_<hz>.npy (records of prepare_hust.py)
Writes: results/predictions/{17C,20C}_{erm,mix}{Y,Z}_s<seed>.npz, results/summaries/hust_axes.txt
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


h70 = _load("h70", "scripts/prepare_hust.py")
g92 = _load("g92", "scripts/hust_confirmation.py")
PROBS = ROOT / "results" / "predictions"
AXES, SEEDS, TASKS = {"Y": 3, "Z": 4}, (8, 9, 10), ("20C", "17C")


def windows(f, col):
    tr, te = [], []
    for c in h70.CLASSES:
        x = np.load(h70.HID / f"{c}_{f}.npy")[:, col]; st = (len(x) - h70.L) // (h70.N - 1)
        W = np.stack([x[i * st:i * st + h70.L] for i in range(h70.N)]); tr.append(W[:800]); te.append(W[800:])
    return np.concatenate(tr), np.concatenate(te)


def mm(X):
    mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return ((X - mn) / (mx - mn)).astype(np.float32)


def train(Xs, Xt, seed, iteration=5000, lr=0.005, bs=256):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(ROOT / "third_party" / "dgfd_benchmark" / "Cross-working condition"))
    import resnet18_1d as models
    X = np.vstack([mm(x) for x in Xs]); y = np.concatenate([np.arange(len(x)) // 800 for x in Xs])
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    X, y, Xt = torch.from_numpy(X).cuda(), torch.from_numpy(y).long().cuda(), torch.from_numpy(mm(Xt)).cuda()
    model = models.CNN_1D(num_classes=9).cuda()
    g = torch.Generator(); g.manual_seed(seed); perm, pos = torch.randperm(len(X), generator=g), 0
    for i in range(1, iteration + 1):
        model.train(); LR = lr / math.pow(1 + 10 * (i - 1) / iteration, 0.75)
        opt = torch.optim.Adam([{"params": model.sharedNet.parameters()}, {"params": model.cls_fc.parameters(), "lr": LR}],
                               lr=LR / 10, weight_decay=5e-4)
        if pos + bs > len(X):
            perm, pos = torch.randperm(len(X), generator=g), 0
        idx = perm[pos:pos + bs].cuda(); pos += bs
        opt.zero_grad(); F.nll_loss(F.log_softmax(model(X[idx])[0], 1), y[idx]).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([F.softmax(model(Xt[j:j + 512])[0], 1) for j in range(0, len(Xt), 512)]).cpu().numpy()


def run(arm):
    for t in TASKS:
        src, tgt = h70.TASKS[t]
        for ax, col in AXES.items():
            Xs = [windows(f, col)[0] for f in src]; Xt = windows(tgt, col)[1]
            if arm == "shiftsim":
                Xs = Xs + g92.mix(g92.chk_module(t), t, Xs, g92.AGENTS[t])
            for s in SEEDS:
                f = PROBS / f"{t}_{'erm' if arm == 'erm' else 'mix'}{ax}_s{s}.npz"
                if f.exists():
                    continue
                t0 = time.time(); P = train(Xs, Xt, s); np.savez_compressed(f, test=P)
                print(t, arm, ax, s, f"{100 * (P.argmax(1) == np.arange(len(P)) // 200).mean():.1f}", f"{time.time() - t0:.0f} s", flush=True)


def analyse():
    out = []
    for t in TASKS:
        for ax in AXES:
            r = {}
            for a in ("erm", "mix"):
                r[a] = np.array([100 * (np.load(PROBS / f"{t}_{a}{ax}_s{s}.npz")["test"].argmax(1) == np.arange(1800) // 200).mean() for s in SEEDS])
            out.append(f"{t} axis {ax}: ERM {r['erm'].mean():.1f} {np.round(r['erm'], 1)}  ShiftSim {r['mix'].mean():.1f} {np.round(r['mix'], 1)}  diff {r['mix'].mean() - r['erm'].mean():+.1f}")
    print("\n".join(out)); (ROOT / "results" / "summaries" / "hust_axes.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    analyse() if sys.argv[1] == "analyse" else run(sys.argv[1])
