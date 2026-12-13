# HUSTbearing: other accelerometer axes
(written 12 Dec 2026, after all results of the paper; before any ShiftSim run on the axes Y and Z)

Why: our ERM reproduces the published value on 17C (64.7 vs 64.9) but not on 20C (68.6 vs 95.0). All 36 recordings were checked first:
the shaft-frequency line lies within 1 % of the nominal value, no file is a duplicate, and windows and labels match the records. The benchmark does
not state which accelerometer axis it uses; we use X. Known when this was written: ERM on 20C with axis Y gives 70.3, 68.7, 67.3 (seeds 8-10)
and with axis Z 99.0 (seed 8).

Data: windows as in scripts/prepare_hust.py, with axis Y or Z instead of X.
Simulators: the eight main simulators of 17C (h2, h3, h4, h9) and 20C (h5-h8), unchanged. They were written and fitted on axis X only.
Arms: ERM (x1) and ShiftSim (x2), axes Y and Z, tasks 17C and 20C, seeds 8-10, 5000 iterations, non-deterministic kernels as in the ERM reproduction.
Exploratory, no hypothesis test. All runs are reported. No arm, seed or axis is added or dropped after seeing the results.
