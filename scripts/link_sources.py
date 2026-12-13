"""Restore the src/ folder of every simulator folder in simulators/.

The released simulator folders hold TASK.md, shift.py, check.py and NOTES.md but no data. check.py and the training
scripts expect the source-condition training arrays in simulators/<task>_<agent>/src/. This script hard-links them
from SHIFTSIM_DATA, or copies them if the data folder is on another drive. Run prepare_pu.py and prepare_hust.py
first; they fill SHIFTSIM_DATA.

Usage:
    python scripts/link_sources.py

Reads:  SHIFTSIM_DATA/dgfd/load*_train.npy, SHIFTSIM_DATA/hust/f*_train.npy
Writes: simulators/<task>_<agent>/src/
"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT  # noqa: E402

# task -> (data subfolder, training files of the source conditions)
SOURCES = {"5C": ("dgfd", [f"load{k}_train.npy" for k in (6, 7, 8)]),
           "7C": ("dgfd", [f"load{k}_train.npy" for k in (6, 8, 9)]),
           "17C": ("hust", [f"f{f}_train.npy" for f in (65, 70, 75)]),
           "20C": ("hust", [f"f{f}_train.npy" for f in (70, 75, 80)])}


def main():
    n = 0
    for d in sorted((ROOT / "simulators").iterdir()):
        task = d.name.split("_")[0]
        if not d.is_dir() or task not in SOURCES or not (d / "shift.py").exists():
            continue
        sub, files = SOURCES[task]
        (d / "src").mkdir(exist_ok=True)
        for f in files:
            src, dst = DATA / sub / f, d / "src" / f
            if dst.exists():
                continue
            if not src.exists():
                sys.exit(f"missing {src}: run scripts/prepare_pu.py and scripts/prepare_hust.py first")
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            n += 1
    print(f"{n} files linked")


if __name__ == "__main__":
    main()
