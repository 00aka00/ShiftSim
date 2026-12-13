"""Validate shift.py; `cnn --hold k` = leave-one-domain-out test of the simulator with the benchmark CNN."""
import ast, importlib.util, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
COND = {6: {'rpm': 1500, 'torque_nm': 0.1, 'force_n': 1000}, 7: {'rpm': 1500, 'torque_nm': 0.7, 'force_n': 400}, 8: {'rpm': 1500, 'torque_nm': 0.7, 'force_n': 1000}}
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
