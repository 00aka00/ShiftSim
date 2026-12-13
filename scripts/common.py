"""Paths and environment settings shared by the scripts in scripts/.

SHIFTSIM_DATA    folder with the prepared arrays (default: data/prepared). The target-condition files are kept
                 here, outside the simulator folders, so that the LLM agents only ever see their source conditions.
SHIFTSIM_PYTHON  Python interpreter with torch and CUDA, used for CNN training and written into the agents' task
                 files (default: the current interpreter).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SHIFTSIM_DATA", ROOT / "data" / "prepared"))
GPU_PYTHON = os.environ.get("SHIFTSIM_PYTHON", sys.executable)

SIMULATORS = ROOT / "simulators"                 # one folder per agent: simulators/<task>_<agent>/
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"            # per-seed softmax outputs on the real target test windows
SUMMARIES = RESULTS / "summaries"                # printed output of each `analyse` step
DG_CODE = ROOT / "third_party" / "dgfd_benchmark" / "Cross-working condition"   # official DG benchmark code

