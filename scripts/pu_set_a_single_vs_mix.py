"""PU set A: each simulator alone versus ShiftSim (the mix of the four), and target-free ways to combine them.

`train` trains the CNN with each set-A simulator alone (SINGLE_k) and with ShiftSim (arm `mix1234`: source window n
is transformed by simulator n mod 4) on seeds 8-10 and stores the softmax outputs; `confirm` adds ERM and ShiftSim
on seeds 11-15. `analyse` compares ShiftSim with the protocol's rules that use no target data: AVG (expected result
of one simulator picked at random), ENS (average of the single models' outputs), CSV (cross-simulator validation:
pick the simulator whose model is most accurate on the other simulators' copies of a source subset), PRUNE (ENS
without the lowest CSV score) and ORACLE (best single simulator by target accuracy, for reference only).
train() is the PU training code used by all later scripts. The stored predictions feed Table II (set A) and Fig. 5.

Protocol: protocols/pu_set_a_single_vs_mix.md (hypotheses M1-M4)

Usage:
    python scripts/pu_set_a_single_vs_mix.py train [task] [agents]   # SINGLE_k and ShiftSim, seeds 8-10
    python scripts/pu_set_a_single_vs_mix.py confirm                 # ERM and ShiftSim, seeds 11-15
    python scripts/pu_set_a_single_vs_mix.py analyse

Reads:  SHIFTSIM_DATA/dgfd/, simulators/{5C,7C}_c{1,2,3,4}/
Writes: results/predictions/<task>_<arm>_s<seed>.npz (and .pt model weights for seeds 8-10),
        results/pu_set_a_single_vs_mix.csv
"""
import importlib.util
import json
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


g80 = _load("g80", "scripts/pu_agents_set_a.py")
HID, COND, TASKS, OUT = g80.HID, g80.COND, g80.TASKS, g80.OUT
CHAINS = ["c1", "c2", "c3", "c4"]
PROBS = ROOT / "results" / "predictions"
SEEDS = (8, 9, 10)
VIDX = np.flatnonzero(np.arange(9600) % 800 < 67)          # CSV subset: 67 windows per class, 804 per source


def chk_module(t):
    sp = importlib.util.spec_from_file_location(f"chk_{t}", OUT / f"{t}_c1" / "check.py")
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def train(chk, Xs, ys, evals, seed, iters=5000, lr=0.005, bs=256):
    """Benchmark ERM recipe of check.py train_cnn(); scales and moves each array to the GPU separately (less RAM).

    Returns the model and its softmax outputs on each array in evals.
    """
    import torch
    import torch.nn.functional as F
    DEV = chk.DEV
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.cat([torch.from_numpy(chk.mm(x)).to(DEV) for x in Xs]); y = torch.from_numpy(np.concatenate(ys)).long().to(DEV)
    model = chk.CNN_1D(12).to(DEV); g = torch.Generator(); g.manual_seed(seed)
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
    return model, predict(chk, model, evals)


def predict(chk, model, evals):
    import torch
    import torch.nn.functional as F
    DEV = chk.DEV
    model.eval(); res = {}
    with torch.no_grad():
        for name, E in evals.items():
            Et = torch.from_numpy(chk.mm(E)).to(DEV)
            res[name] = torch.cat([F.softmax(model(Et[j:j + 512]), 1) for j in range(0, len(Et), 512)]).cpu().numpy()
            del Et
    torch.cuda.empty_cache()
    return res


def train_task(t, only=None):
    src, tgt = TASKS[t]
    chk = chk_module(t); PROBS.mkdir(exist_ok=True)
    chains = [c for c in CHAINS if (OUT / f"{t}_{c}" / "shift.py").exists() and (only is None or c in only)]
    sims = {c: chk.shift_module(OUT / f"{t}_{c}" / "shift.py") for c in chains}
    Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
    y = np.arange(9600) // 800
    Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
    V = {c: np.concatenate([chk.apply(sims[c], X[VIDX], COND[k], COND[tgt], 0) for X, k in zip(Xs, src)]) for c in chains}
    evals = {"test": Xt, **{f"V_{c}": V[c] for c in chains}}
    print(t, "chains", chains, flush=True)
    import torch
    # models saved earlier: add their predictions on the copies V_j of simulators added since
    for f in sorted(PROBS.glob(f"{t}_*_s*.npz")):
        old = dict(np.load(f)); miss = {k: v for k, v in evals.items() if k not in old}
        if miss and f.with_suffix(".pt").exists():
            model = chk.CNN_1D(12).to(chk.DEV); model.load_state_dict(torch.load(f.with_suffix(".pt"), map_location=chk.DEV))
            old.update({k: v.astype(np.float16) for k, v in predict(chk, model, miss).items()})
            np.savez_compressed(f, **old); print("filled", f.name, list(miss), flush=True)

    def run(name, T, seeds=SEEDS):
        for s in seeds:
            f = PROBS / f"{t}_{name}_s{s}.npz"
            if f.exists():
                continue
            t0 = time.time()
            model, P = train(chk, Xs + T, [y] * (len(Xs) + len(T)), evals, s)
            import torch
            torch.save(model.state_dict(), f.with_suffix(".pt"))
            np.savez_compressed(f, **{k: v.astype(np.float16) for k, v in P.items()})
            print(f"{t} {name} seed {s}: test {(P['test'].argmax(1) == np.arange(2400) // 200).mean():.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)

    for c in chains:
        if all((PROBS / f"{t}_{c}_s{s}.npz").exists() for s in SEEDS):
            continue
        run(c, [chk.apply(sims[c], X, COND[k], COND[tgt], 0) for X, k in zip(Xs, src)])
    tag = "mix" + "".join(c[1:] for c in chains)
    if len(chains) == len(CHAINS) and not all((PROBS / f"{t}_{tag}_s{s}.npz").exists() for s in SEEDS):
        T = []
        for X, k in zip(Xs, src):
            Y = np.empty_like(X)
            for i, c in enumerate(chains):
                rows = np.flatnonzero(np.arange(len(X)) % len(chains) == i)
                Y[rows] = chk.apply(sims[c], X[rows], COND[k], COND[tgt], 0)
            T.append(Y)
        run(tag, T)


def confirm(t, seeds=(11, 12, 13, 14, 15)):
    """ShiftSim (`mix1234`) and ERM on seeds 11-15; added after the results of seeds 8-10 had been seen."""
    src, tgt = TASKS[t]
    chk = chk_module(t); PROBS.mkdir(exist_ok=True)
    sims = {c: chk.shift_module(OUT / f"{t}_{c}" / "shift.py") for c in CHAINS}
    Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
    y = np.arange(9600) // 800; yt = np.arange(2400) // 200
    Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
    T = []
    for X, k in zip(Xs, src):
        Y = np.empty_like(X)
        for i, c in enumerate(CHAINS):
            rows = np.flatnonzero(np.arange(len(X)) % len(CHAINS) == i)
            Y[rows] = chk.apply(sims[c], X[rows], COND[k], COND[tgt], 0)
        T.append(Y)
    for s in seeds:
        for name, extra in (("erm", []), ("mix1234", T)):
            f = PROBS / f"{t}_{name}_s{s}.npz"
            if f.exists():
                continue
            t0 = time.time()
            _, P = train(chk, Xs + extra, [y] * (len(Xs) + len(extra)), {"test": Xt}, s)
            np.savez_compressed(f, test=P["test"].astype(np.float16))
            print(f"{t} {name} seed {s}: test {(P['test'].argmax(1) == yt).mean():.4f}  ({time.time() - t0:.0f} s)", flush=True)


def analyse():
    import pandas as pd
    yt = np.arange(2400) // 200
    yv = np.concatenate([np.arange(9600)[VIDX] // 800] * 3)
    acc = lambda P, yy: float((P.argmax(1) == yy).mean())
    rows = []
    for t in TASKS:
        chains = [c for c in CHAINS if all((PROBS / f"{t}_{c}_s{s}.npz").exists() for s in SEEDS)]
        if not chains:
            continue
        tag = "mix" + "".join(c[1:] for c in chains)
        for s in SEEDS:
            P = {c: dict(np.load(PROBS / f"{t}_{c}_s{s}.npz")) for c in chains}
            P = {c: {k: v.astype(np.float32) for k, v in d.items()} for c, d in P.items()}
            single = {c: acc(P[c]["test"], yt) for c in chains}
            csv = {c: np.mean([acc(P[c][f"V_{j}"], yv) for j in chains if j != c]) for c in chains}
            for c in chains:
                rows.append(dict(task=t, seed=s, arm=f"SINGLE_{c}", test_acc=single[c], csv_score=csv[c]))
            rows.append(dict(task=t, seed=s, arm="AVG", test_acc=np.mean(list(single.values()))))
            rows.append(dict(task=t, seed=s, arm="ENS", test_acc=acc(np.mean([P[c]["test"] for c in chains], 0), yt)))
            best = max(chains, key=csv.get); worst = min(chains, key=csv.get)
            rows.append(dict(task=t, seed=s, arm="CSV", test_acc=single[best], pick=best))
            rows.append(dict(task=t, seed=s, arm="PRUNE", test_acc=acc(np.mean([P[c]["test"] for c in chains if c != worst], 0), yt), pick=f"-{worst}"))
            rows.append(dict(task=t, seed=s, arm="ORACLE", test_acc=max(single.values())))
            fm = PROBS / f"{t}_{tag}_s{s}.npz"
            if fm.exists():
                rows.append(dict(task=t, seed=s, arm="MIX", test_acc=acc(np.load(fm)["test"].astype(np.float32), yt)))
    R = pd.DataFrame(rows); R.to_csv(ROOT / "results" / "pu_set_a_single_vs_mix.csv", index=False)
    print(R.to_string(index=False))
    M = R.pivot_table(index="arm", columns="task", values="test_acc", sort=False) * 100
    print("\nmean of seeds (%), S0 CNN ERM: 5C 35.8, 7C 50.2\n", M.round(1).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "confirm":
        for t in TASKS:
            confirm(t)
    elif sys.argv[1] == "train":
        for t in (sys.argv[2].split(",") if len(sys.argv) > 2 else TASKS):
            train_task(t, sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    else:
        analyse()
