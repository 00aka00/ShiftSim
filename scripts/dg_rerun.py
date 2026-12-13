"""DG baselines and DG + ShiftSim, using the official DCORAL, CNN-C and DGNIS code of the Zhao et al. benchmark.

Re-runs the three DG methods on our data on seeds 8-15 with deterministic kernels, evaluating the target once after
the last iteration, and trains the published-best method of each task (DCORAL on 5C, DGNIS on 7C, CNN-C on HUST)
with ShiftSim copies added (`<dg>_mix`). Each simulated copy keeps the domain label of its source condition. PU
uses set B (5C: c5-c8; 7C: c5, c6, c13, c8), HUST the main sets. `analyse` prints each method against ERM and the
published values, and the primary test D1, DG + ShiftSim > DG (one-sided paired t, Holm over the four tasks).
Feeds Tables II and III and Fig. 3.

Protocol: protocols/dg_rerun.md (hypothesis D1)

Usage:
    python scripts/dg_rerun.py run [primary|others|all] [task ...]   # primary: best DG method and DG + ShiftSim
    python scripts/dg_rerun.py analyse

Reads:  third_party/dgfd_benchmark/Cross-working condition/ (resnet18_1d.py, utils.py), SHIFTSIM_DATA/, simulators/
Writes: results/predictions/<task>_{dcoral,cnnc,dgnis,<dg>_mix}_s<seed>.npz
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / "third_party" / "dgfd_benchmark" / "Cross-working condition"


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


g92 = _load("g92", "scripts/hust_confirmation.py")
g95 = _load("g95", "scripts/genaug_tuned.py")
PROBS = g92.PROBS
SEEDS = range(8, 16)
METHODS = ["dcoral", "cnnc", "dgnis"]
# published-best DG method per task, fixed in the protocol
BEST = {"5C": "dcoral", "7C": "dgnis", "17C": "cnnc", "20C": "cnnc"}
# PU simulator set used for DG + ShiftSim (set B)
PUSET = {"5C": ["c5", "c6", "c7", "c8"], "7C": ["c5", "c6", "c13", "c8"]}


def official():
    sys.path.insert(0, str(OFF))
    import resnet18_1d as models   # noqa
    import utils as U              # noqa
    return models, U


def zscore(Z):                      # as the official data_loader_1d.zscore: per-window min-max, despite the name
    Z = np.asarray(Z, np.float64)
    mx, mn = Z.max(axis=1), Z.min(axis=1)
    return ((Z - mn[:, None]) / (mx - mn)[:, None]).astype(np.float32)


def mix_copies(t, R, Xs):
    """ShiftSim copies: source window n is transformed by simulator n mod 4 (PU set B or the HUST main set)."""
    if t in ("17C", "20C"):
        return g92.mix(R["chk"], t, Xs, g92.AGENTS[t])
    chk, C = R["chk"], g95._load("g81", "scripts/pu_set_a_single_vs_mix.py").COND
    sims = [chk.shift_module(g92.OUT / f"{t}_{c}" / "shift.py") for c in PUSET[t]]
    T = []
    for X, k in zip(Xs, R["src"]):
        Y = np.empty_like(X); n = np.arange(len(X)) % 4
        for i, m in enumerate(sims):
            Y[n == i] = chk.apply(m, X[n == i], C[k], C[R["tgt"]], 0)
        T.append(Y)
    return T


def train(method, Xs, Ts, Xt, ncls, seed, iters=5000, bs=256):
    """Official training loop of DCORAL.py / CNN-C.py / DGNIS.py (see protocol); returns softmax probabilities on Xt."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    models, U = official()
    torch.manual_seed(seed); torch.cuda.manual_seed(seed); np.random.seed(seed)
    feats, labs = [], []
    for d, X in enumerate(Xs):
        y = np.arange(len(X)) // (len(X) // ncls)
        feats.append(zscore(X)); labs.append(np.stack([y, np.full(len(X), d)], 1))
        if Ts:
            feats.append(zscore(Ts[d])); labs.append(np.stack([y, np.full(len(X), d)], 1))
    ds = torch.utils.data.TensorDataset(torch.from_numpy(np.concatenate(feats)), torch.from_numpy(np.concatenate(labs)).long())
    g = torch.Generator(); g.manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, generator=g, num_workers=0)
    model = (models.DGNIS(num_classes=ncls) if method == "dgnis" else models.CNN_1D(num_classes=ncls)).cuda()
    lr = 0.0001 if method == "dgnis" else 0.001
    it = iter(loader)
    for i in range(1, iters + 1):
        model.train()
        LR = lr / math.pow((1 + 10 * (i - 1) / iters), 0.75)
        if method == "dgnis":
            opt = torch.optim.Adam([{"params": model.sharedNet1.parameters()}, {"params": model.sharedNet2.parameters()},
                                    {"params": model.cls_fc_1.parameters(), "lr": LR}, {"params": model.cls_fc_2.parameters(), "lr": LR},
                                    {"params": model.cls_fc_3.parameters(), "lr": LR}, {"params": model.test_domain_fc.parameters(), "lr": LR}],
                                   lr=LR / 10, weight_decay=5e-4)
        else:
            opt = torch.optim.Adam([{"params": model.sharedNet.parameters()}, {"params": model.cls_fc.parameters(), "lr": LR}],
                                   lr=LR / 10, weight_decay=5e-4)
        try:
            x, lab = next(it)
        except StopIteration:
            it = iter(loader); x, lab = next(it)
        x, lab = x.cuda(), lab.cuda()
        lambd = 2 / (1 + math.exp(-10 * i / iters)) - 1
        dom = [lab[:, 1] == d for d in range(3)]
        if method == "dcoral":
            pred, f = model(x); y = lab[:, 0]
            fs = [f[m] for m in dom]; n = min(len(a) for a in fs); fs = [a[:n] for a in fs]
            cls = F.nll_loss(F.log_softmax(pred, dim=1), y)
            loss = cls + (U.CORAL(fs[0], fs[1]) + U.CORAL(fs[0], fs[2]) + U.CORAL(fs[1], fs[2])) * lambd
        elif method == "cnnc":
            pred, f = model(x); y = lab[:, 0]
            cen = U.Center_loss(ncls).cuda()
            loss = F.nll_loss(F.log_softmax(pred, dim=1), y) + cen(f, y) * lambd
        else:
            p1, p2, p3, f, dp = model(x)
            tdl = nn.CrossEntropyLoss()(dp, lab[:, 1])
            cls = 0
            for p, m in zip((p1, p2, p3), dom):
                if m.sum() > 0:
                    cls = cls + F.nll_loss(F.log_softmax(p[m], dim=1), lab[m][:, 0])
            fs = [f[m] for m in dom]; n = min(len(a) for a in fs); fs = [a[:n] for a in fs]
            mmd = U.CORAL(fs[0], fs[1]) + U.CORAL(fs[0], fs[2]) + U.CORAL(fs[1], fs[2])
            a, pos, neg = U.BatchHardTripletSelector()(f, lab[:, 0])
            trip = U.TripletLoss(margin=5).cuda()(a, pos, neg)
            loss = cls + tdl + mmd * lambd + trip * lambd
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); sm = nn.Softmax(dim=1)
    with torch.no_grad():
        E = torch.from_numpy(zscore(Xt)).cuda(); out = []
        for j in range(0, len(E), 512):
            if method == "dgnis":                 # source-specific heads weighted by the domain classifier
                p1, p2, p3, _, dp = model(E[j:j + 512]); w = sm(dp)
                out.append(sm(p1) * w[:, :1] + sm(p2) * w[:, 1:2] + sm(p3) * w[:, 2:3])
            else:
                out.append(sm(model(E[j:j + 512])[0]))
        P = torch.cat(out).cpu().numpy()
    del model; torch.cuda.empty_cache()
    return P


def run(tasks, part="all"):
    """part: 'primary' = the task's published-best DG method, alone and with ShiftSim; 'others' = the other two
    DG methods; 'all' = both."""
    g92.det()
    for t in tasks:
        R = g95.rig(t)
        Xs = [g95.load(R["tr"](k)) for k in R["src"]]; Xt = g95.load(R["te"](R["tgt"]))
        prim = [(BEST[t], False), (BEST[t], True)]
        rest = [(m, False) for m in METHODS if m != BEST[t]]
        jobs = prim if part == "primary" else rest if part == "others" else prim + rest
        Ts = None
        for m, withmix in jobs:
            name = m + ("_mix" if withmix else "")
            if withmix and Ts is None:
                Ts = mix_copies(t, R, Xs)
            for s in SEEDS:
                f = PROBS / f"{t}_{name}_s{s}.npz"
                if f.exists():
                    continue
                import torch
                P = None
                for attempt in range(120):          # the GPU is shared with other jobs: on out-of-memory, wait and retry
                    t0 = time.time()
                    try:
                        P = train(m, Xs, Ts if withmix else None, Xt, R["ncls"], s)
                        break
                    except RuntimeError as e:
                        if "out of memory" not in str(e):
                            raise
                        print(f"{t} {name} seed {s}: out of memory, retry {attempt + 1} in 2 min", flush=True)
                        torch.cuda.empty_cache(); time.sleep(120)
                assert P is not None
                np.savez_compressed(f, test=P.astype(np.float16))
                print(f"{t} {name} seed {s}: done ({time.time() - t0:.0f} s)", flush=True)


def analyse():
    from scipy import stats

    def a(t, n):
        k = 12 if t in ("5C", "7C") else 9; N_ = 2400 if k == 12 else 1800
        yt = np.arange(N_) // (N_ // k)
        return 100 * np.array([(np.load(PROBS / f"{t}_{n}_s{s}.npz")["test"].astype(np.float32).argmax(1) == yt).mean() for s in SEEDS])
    # published accuracy (%), Tables F.2 and F.5 of the benchmark supplement
    PUB = {"5C": dict(dcoral=39.45, cnnc=34.72, dgnis=25.65, erm=32.47), "7C": dict(dcoral=51.34, cnnc=48.41, dgnis=56.27, erm=54.64),
           "17C": dict(dcoral=72.56, cnnc=76.94, dgnis=58.83, erm=64.92), "20C": dict(dcoral=92.26, cnnc=95.21, dgnis=76.25, erm=95.02)}
    # ShiftSim arm with the same simulators as DG + ShiftSim
    MIXN = {"5C": "mixB", "7C": "mixB", "17C": "mix", "20C": "mix"}
    prim = []
    for t in ("5C", "7C", "17C", "20C"):
        E = a(t, "ermdet") if t in ("5C", "7C") else a(t, "erm")
        print(f"== {t}  ERM (deterministic) {E.mean():.1f} ({E.std(ddof=1):.1f}), published ERM {PUB[t]['erm']}")
        for m in METHODS:
            v = a(t, m); d = v - E
            print(f"{m:7s} {v.mean():5.1f} ({v.std(ddof=1):4.1f})  published {PUB[t][m]:5.2f}  vs ERM {d.mean():+5.1f} "
                  f"wins {(d > 0).sum()}/8 paired p(2s) {stats.ttest_rel(v, E).pvalue:.4f}")
        b = BEST[t]; D, DM, M = a(t, b), a(t, b + "_mix"), a(t, MIXN[t])
        d = DM - D; p = stats.ttest_rel(DM, D, alternative="greater").pvalue
        print(f"{b}+MIX {DM.mean():.1f} ({DM.std(ddof=1):.1f}) - {b} {d.mean():+.1f}, wins {(d > 0).sum()}/8, paired p {p:.4g}")
        if t in ("17C", "20C"):
            dm = DM - M
            print(f"{b}+MIX - MIX {dm.mean():+.1f}, wins {(dm > 0).sum()}/8, paired p(2s) {stats.ttest_rel(DM, M).pvalue:.4f}")
        else:
            print(f"{b}+MIX - MIX set B {DM.mean() - M.mean():+.1f}, Welch p(2s) {stats.ttest_ind(DM, M, equal_var=False).pvalue:.4f}")
        prim.append((t, p))
    prim.sort(key=lambda x: x[1])
    for i, (t, p) in enumerate(prim):
        thr = 0.05 / (len(prim) - i)
        print(f"Holm D1 {t}: p={p:.4g} threshold {thr:.4f} -> {'met' if p <= thr else 'not met'}")


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    part = rest.pop(0) if rest and rest[0] in ("primary", "others", "all") else "all"
    analyse() if cmd == "analyse" else run(rest or ["5C", "7C", "17C", "20C"], part)
