"""Reproduce the ERM baseline of the DG benchmark on HUSTbearing tasks 17C-20C (Section IV-A).

Same official CNN_1D and ERM.py training loop as erm_reproduction_pu.py, on the windows built by prepare_hust.py.
Checks that our window construction reproduces the published ERM accuracy after the last iteration (Table F.5 of
the benchmark supplement: 64.92 / 96.71 / 96.24 / 95.02, mean 88.22).

Protocol: protocols/erm_reproduction_hust.md

Usage:
    python scripts/erm_reproduction_hust.py [seeds]   # comma-separated, default 8,9,10

Reads:  SHIFTSIM_DATA/hust/f*_{train,test}.npy
Writes: results/erm_reproduction_hust.csv (one row appended per task and seed)
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "dgfd_benchmark" / "Cross-working condition"))
import resnet18_1d as models  # noqa: E402

s = importlib.util.spec_from_file_location("h70", ROOT / "scripts/prepare_hust.py")
h70 = importlib.util.module_from_spec(s); s.loader.exec_module(h70)
HID, TASKS = h70.HID, h70.TASKS
K = len(h70.CLASSES)


def mm(X):
    mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return (X - mn) / (mx - mn)


def run(task, seed, iteration=5000, lr=0.005, bs=256):
    src, tgt = TASKS[task]
    X = np.vstack([mm(np.load(HID / f"f{f}_train.npy")) for f in src]).astype(np.float32)
    y = np.concatenate([np.arange(800 * K) // 800 for _ in src])
    Xt = mm(np.load(HID / f"f{tgt}_test.npy")).astype(np.float32); yt = np.arange(len(Xt)) // 200
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    dev = "cuda"
    Xg, yg = torch.from_numpy(X).to(dev), torch.from_numpy(y).long().to(dev)
    Xtg, ytg = torch.from_numpy(Xt).to(dev), torch.from_numpy(yt).long().to(dev)
    model = models.CNN_1D(num_classes=K).to(dev)
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    perm, pos, accs = torch.randperm(len(X), generator=g), 0, []
    for i in range(1, iteration + 1):
        model.train()
        LR = lr / math.pow(1 + 10 * (i - 1) / iteration, 0.75)
        opt = torch.optim.Adam([{"params": model.sharedNet.parameters()}, {"params": model.cls_fc.parameters(), "lr": LR}],
                               lr=LR / 10, weight_decay=5e-4)
        if pos + bs > len(X):
            perm, pos = torch.randperm(len(X), generator=g), 0
        idx = perm[pos:pos + bs].to(dev); pos += bs
        opt.zero_grad()
        out, _ = model(Xg[idx])
        F.nll_loss(F.log_softmax(out, 1), yg[idx]).backward()
        opt.step()
        if i % 100 == 0:
            model.eval()
            with torch.no_grad():
                pr = torch.cat([model(Xtg[j:j + 512])[0].argmax(1) for j in range(0, len(Xtg), 512)])
            accs.append(float((pr == ytg).float().mean()))
    return accs


def main():
    seeds = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [8, 9, 10]
    f = ROOT / "results" / "erm_reproduction_hust.csv"; f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text("task,seed,last,max_ckpt,mean_last10,seconds\n")
    for t in TASKS:
        for sd in seeds:
            t0 = time.time(); a = run(t, sd)
            line = f"{t},{sd},{a[-1]:.4f},{max(a):.4f},{np.mean(a[-10:]):.4f},{time.time() - t0:.0f}"
            print(line, flush=True)
            with open(f, "a") as fh:
                fh.write(line + "\n")


if __name__ == "__main__":
    main()
