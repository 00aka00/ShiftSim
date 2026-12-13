"""Split the PU file of the Zhao, Zio and Shen DG benchmark (RESS 2024) into per-condition arrays.

Data preparation for the PU tasks 5C and 7C (Table I of the paper). Input is C-PUdata12.mat, the official file of
github.com/CHAOZHAO-1/Domain-generalization-fault-diagnosis-benchmark.

Condition keys (Table B.2 of the benchmark supplement and the task list of its ERM.py):
    load6 = 1500 r/min, 0.1 Nm, 1000 N      load7 = 1500 r/min, 0.7 Nm, 400 N
    load8 = 1500 r/min, 0.7 Nm, 1000 N      load9 =  900 r/min, 0.7 Nm, 1000 N
Rows: load{k}_train 9600 x 3200 (800 per class, label = row // 800); load{k}_test 2400 x 3200 (label = row // 200).
Each simulator folder later gets links to its source-condition training files only (link_sources.py).

Usage:
    python scripts/prepare_pu.py

Reads:  data/dgfd/C-PUdata12.mat
Writes: SHIFTSIM_DATA/dgfd/load{6,7,8,9}_{train,test}.npy
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU_PYTHON  # noqa: E402
HID = DATA / "dgfd"
DOMAINS = {6: "1500 rpm, 0.1 Nm, 1000 N", 7: "1500 rpm, 0.7 Nm, 400 N", 8: "1500 rpm, 0.7 Nm, 1000 N", 9: "900 rpm, 0.7 Nm, 1000 N"}
# task -> (source conditions, target condition); the paper uses 5C and 7C
TASKS = {"5C": ([6, 7, 8], 9), "6C": ([6, 7, 9], 8), "7C": ([6, 8, 9], 7), "8C": ([7, 8, 9], 6)}
PUBLISHED = {  # Table F.2 of the benchmark supplement: accuracy (%) on 5C-8C, mean of 5 trials
    "ERM": [32.47, 99.23, 54.64, 98.65], "DDC": [31.77, 98.71, 51.50, 97.75], "DANN": [38.76, 98.40, 51.67, 98.19],
    "DCORAL": [39.45, 99.14, 51.34, 99.04], "CNN-C": [34.72, 99.31, 48.41, 98.35], "IEDGNet": [31.89, 98.18, 53.97, 95.40],
    "CCDG": [28.17, 98.36, 54.97, 97.72], "DGNIS": [25.65, 75.78, 56.27, 70.22]}


def main():
    HID.mkdir(parents=True, exist_ok=True)
    d = sio.loadmat(ROOT / "data/dgfd/C-PUdata12.mat")
    for k in DOMAINS:
        for part in ("train", "test"):
            X = d[f"load{k}_{part}"].astype(np.float32)
            np.save(HID / f"load{k}_{part}.npy", X)
            print(k, part, X.shape)


if __name__ == "__main__":
    main()
