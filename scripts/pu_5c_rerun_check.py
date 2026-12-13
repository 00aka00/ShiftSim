"""Re-run check for PU 5C set B: repeat set-A runs on the machine and code used for set B.

Re-trains ERM (seeds 8, 12; arm name `ermRE`) and ShiftSim with set A (c1-c4; seeds 8, 9, 12; `mixRE`), so that the
set-B result can be compared with set A without a change of machine or code in between. Not a pre-specified test;
it measures the run-to-run drift of the non-deterministic PU training.

Usage:
    python scripts/pu_5c_rerun_check.py

Reads:  SHIFTSIM_DATA/dgfd/, simulators/5C_c1 ... 5C_c4
Writes: results/predictions/5C_{ermRE,mixRE}_s<seed>.npz; printed output in results/summaries/pu_5c_rerun_check.txt
"""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("g85", ROOT / "scripts" / "pu_5c_set_b.py")
g85 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g85)
g81, HID, COND, go, mix, t, src, tgt = g85.g81, g85.HID, g85.COND, g85.go, g85.mix, g85.t, g85.src, g85.tgt
y, yt = np.arange(9600) // 800, np.arange(2400) // 200
chk = g81.chk_module(t)
Xs = [np.array(np.load(HID / f"load{k}_train.npy", mmap_mode="r")) for k in src]
Xt = np.array(np.load(HID / f"load{tgt}_test.npy", mmap_mode="r"))
for s in (8, 12):
    go(chk, "ermRE", t, s, Xs, [], Xt, y, yt)
T = mix(chk, Xs, ["c1", "c2", "c3", "c4"])
for s in (8, 9, 12):
    go(chk, "mixRE", t, s, Xs, T, Xt, y, yt)
