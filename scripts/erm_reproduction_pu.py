"""Reproduce the ERM baseline of the Zhao, Zio and Shen DG benchmark on PU tasks 5C-8C (Section IV-A).

Checks the data split and training recipe against the published table before any simulator is used. Model: the
official CNN_1D (third_party/dgfd_benchmark/Cross-working condition/resnet18_1d.py). Training: the loop of the
official ERM.py (Adam, lr 0.005 / (1 + 10 p)^0.75 with the backbone at lr/10, weight decay 5e-4, batch 256,
5000 iterations, per-row min-max scaling, shuffled rows of the three source conditions). The only change is
next(it) instead of it.next(). For each task and seed the script reports the target accuracy after the last
iteration (the value compared with the paper), the maximum over checkpoints every 100 iterations (optimistic, since
it is selected on the target test set) and the mean of the last 10 checkpoints. Needs torch with CUDA.

Protocol: protocols/erm_reproduction_pu.md

Usage:
    python scripts/erm_reproduction_pu.py [seeds]     # comma-separated, default 8,9,10

Reads:  SHIFTSIM_DATA/dgfd/load*_{train,test}.npy
Writes: results/erm_reproduction_pu.csv (one row appended per task and seed)
"""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402
HID = DATA / "dgfd"
TASKS = {"5C": ([6, 7, 8], 9), "6C": ([6, 7, 9], 8), "7C": ([6, 8, 9], 7), "8C": ([7, 8, 9], 6)}
OUT = ROOT / "results"


def mm(X):
    mn, mx = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return (X - mn) / (mx - mn)


def run(task, seed, iteration=5000, lr=0.005, bs=256):
    src, tgt = TASKS[task]
    X = np.vstack([mm(np.load(HID / f"load{k}_train.npy")) for k in src]).astype(np.float32)
    y = np.concatenate([np.arange(len(X) // 3) // 800 for _ in src])
    Xt = mm(np.load(HID / f"load{tgt}_test.npy")).astype(np.float32); yt = np.arange(len(Xt)) // 200
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"
    Xg, yg = torch.from_numpy(X).to(dev), torch.from_numpy(y).long().to(dev)
    Xtg, ytg = torch.from_numpy(Xt).to(dev), torch.from_numpy(yt).long().to(dev)
    model = models.CNN_1D(num_classes=12).to(dev)
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    perm, pos = torch.randperm(len(X), generator=g), 0
    accs = []
    for i in range(1, iteration + 1):
        model.train()
        LR = lr / math.pow(1 + 10 * (i - 1) / iteration, 0.75)
        opt = torch.optim.Adam([{"params": model.sharedNet.parameters()}, {"params": model.cls_fc.parameters(), "lr": LR}],
                               lr=LR / 10, weight_decay=5e-4)                       # re-created every step, as in ERM.py
        if pos + bs > len(X):                                                       # drop last batch, reshuffle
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
            if i % 1000 == 0:
                print(f'  {task} seed {seed} iter {i} target acc {accs[-1]:.4f}', flush=True)   # progress output
    return accs


def main():
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [8, 9, 10]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "erm_reproduction_pu.csv"
    if not f.exists():
        f.write_text("task,seed,last,max_ckpt,mean_last10,seconds\n")
    for t in TASKS:
        for s in seeds:
            t0 = time.time(); a = run(t, s)
            line = f"{t},{s},{a[-1]:.4f},{max(a):.4f},{np.mean(a[-10:]):.4f},{time.time() - t0:.0f}"
            print(line, flush=True)
            with open(f, "a") as fh:
                fh.write(line + "\n")


if __name__ == "__main__":
    main()
