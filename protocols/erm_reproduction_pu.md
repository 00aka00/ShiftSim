*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# PU domain-generalisation benchmark: task definition and ERM reproduction
(written 30 Nov 2026, before any LLM run of this study; the ERM reproduction was started at the same time, its numbers
were not known when this was written)

This protocol covers the benchmark task, the published table and the ERM reproduction (B1).

## Benchmark
External and fixed yardstick:
Zhao, Zio & Shen, "Domain generalization for cross-domain fault diagnosis: an application-oriented perspective
and a benchmark study", Reliability Engineering & System Safety 245 (2024) 109964, with public code
(github.com/CHAOZHAO-1/Domain-generalization-fault-diagnosis-benchmark) and the authors' preprocessed data file
C-PUdata12.mat. Eight DG methods trained by the authors (ERM, DDC, DANN, DCORAL, CNN-C, IEDGNet, CCDG, DGNIS),
1-D CNN backbone (43.5 k parameters, ~32 M multiply-accumulates per window), results = Table F.2 of the
supplement (mean of 5 trials).

## Task (identical to the benchmark)
PU (Paderborn) bearings, 12 fault classes (no healthy class), windows of 3200 samples. Four working conditions:
load6 1500 rpm/0.1 Nm/1000 N, load7 1500 rpm/0.7 Nm/400 N, load8 1500 rpm/0.7 Nm/1000 N, load9 900 rpm/0.7 Nm/1000 N.
Tasks 5C (sources 6,7,8 -> target 9), 6C (6,7,9 -> 8), 7C (6,8,9 -> 7), 8C (7,8,9 -> 6).
Training data: load{k}_train of the 3 source domains (800 windows per class each, 28 800 windows). Test: load{t}_test
of the target (200 per class, 2400 windows), never seen by anyone, kept outside the project. No target data of
any kind is used for training, selection or tuning. Metric: accuracy (the benchmark's), per task and average.

Published averages: ERM 71.24, DDC 69.93, DANN 71.75, DCORAL 72.24 (best), CNN-C 70.20, IEDGNet 69.86,
CCDG 69.81, DGNIS 56.98. Hard tasks: 5C (best 39.45) and 7C (best 56.27).

## Arms
B0  Published Table F.2 (8 methods).
B1  Our reproduction of ERM with the official model and training loop (scripts/erm_reproduction_pu.py), 3 seeds,
    accuracy at the last iteration. Sanity check of the setup, not a competitor.

## Hypothesis and prediction
P1  B1 average within 5 points of the published ERM average (71.24). Prediction: met.
Every run is reported, including failures.
