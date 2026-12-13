"""Build the HUSTbearing windows of the DG benchmark tasks 17C-20C (Zhao, Zio and Shen, RESS 2024).

Data preparation for the HUST tasks 17C and 20C (Table I of the paper). The dataset
(github.com/CHAOZHAO-1/HUSTbearing-dataset) has 9 health states x 4 motor frequencies (65/70/75/80 Hz); each task
uses three frequencies as sources and the fourth as target. The authors did not publish their preprocessed file, so
the windows are built here following Appendix E of the benchmark supplement: 1000 windows of 3200 samples per
class and condition, the first 800 for training and the last 200 for testing. Choices the authors do not state:
channel X; windows evenly spaced over the 262 144-sample record (stride 259, so they overlap); the 200 test windows
are the last 200 in time and overlap the training windows of the same record only at the border.
erm_reproduction_hust.py checks the construction by reproducing the benchmark's ERM accuracy.

Usage:
    python scripts/prepare_hust.py download   # 36 text files (about 450 MB), each deleted after parsing
    python scripts/prepare_hust.py build      # cut the windows

Reads:  data/hust_raw/list.json (download links)
Writes: SHIFTSIM_DATA/hust/<class>_<hz>.npy (parsed records), SHIFTSIM_DATA/hust/f{65,70,75,80}_{train,test}.npy
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/hust_raw"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402
HID = DATA / "hust"
# file prefixes in the order of the dataset README: healthy, then medium and severe inner race, outer race,
# ball and combined faults
CLASSES = ["H", "0.5X_I", "I", "0.5X_O", "O", "0.5X_B", "B", "0.5X_C", "C"]
NAMES = ["healthy", "inner_medium", "inner_severe", "outer_medium", "outer_severe", "ball_medium", "ball_severe",
         "combo_medium", "combo_severe"]
FREQS = [65, 70, 75, 80]
# Table B.2 of the supplement lists 18C as [65, 75, 80] -> 75, which has the target among its sources (a typo).
# The only consistent reading is:
TASKS = {"17C": ([65, 70, 75], 80), "18C": ([65, 70, 80], 75), "19C": ([65, 75, 80], 70), "20C": ([70, 75, 80], 65)}
# Table F.5 of the benchmark supplement: accuracy (%) on 17C-20C
PUBLISHED = {"ERM": [64.92, 96.71, 96.24, 95.02], "DDC": [71.80, 90.59, 95.13, 88.52], "DANN": [70.54, 94.99, 95.41, 94.82],
             "DCORAL": [72.56, 93.32, 98.54, 92.26], "CNN-C": [76.94, 92.70, 99.34, 95.21], "IEDGNet": [76.74, 95.02, 98.18, 94.14],
             "CCDG": [59.72, 85.41, 96.51, 79.03], "DGNIS": [58.83, 83.90, 87.64, 76.25]}
L, N = 3200, 1000           # window length, windows per class and condition


def fname(c, f):
    return f"{c}_{f}Hz.xls"


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    L_ = {x["path"]: x["url"] for x in json.loads((RAW / "list.json").read_text())}
    for c in CLASSES:
        for f in FREQS:
            out = RAW / fname(c, f)
            if out.exists() or (HID / f"{c}_{f}.npy").exists():
                continue
            subprocess.run([sys.executable, "-m", "gdown", L_[f"raw data/{fname(c, f)}"], "-O", str(out), "-q"], check=True)
            parse(c, f)


def parse(c, f):
    HID.mkdir(parents=True, exist_ok=True)
    p = RAW / fname(c, f)
    lines = p.read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "Data") + 1
    D = pd.read_csv(p, sep="\t", skiprows=start, header=None, engine="python", on_bad_lines="skip")
    D = D.apply(pd.to_numeric, errors="coerce").dropna()
    np.save(HID / f"{c}_{f}.npy", D.to_numpy(np.float32))       # columns: time, speed, X, Y, Z
    p.unlink()
    print(c, f, D.shape, flush=True)


def build():
    for f in FREQS:
        tr, te = [], []
        for c in CLASSES:
            A = np.load(HID / f"{c}_{f}.npy"); x = A[:, 2]              # channel X
            st = (len(x) - L) // (N - 1)
            W = np.stack([x[i * st:i * st + L] for i in range(N)])
            tr.append(W[:800]); te.append(W[800:])
        np.save(HID / f"f{f}_train.npy", np.concatenate(tr)); np.save(HID / f"f{f}_test.npy", np.concatenate(te))
        print(f, np.concatenate(tr).shape, np.concatenate(te).shape)


if __name__ == "__main__":
    {"download": download, "build": build}[sys.argv[1]]()
