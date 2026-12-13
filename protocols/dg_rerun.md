*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Protocol: re-run of published DG methods with the official code, and DG + MIX — written 7 Dec 2026, before any run

Why: the paper compared MIX with DG accuracies quoted from Zhao, Zio & Shen (RESS 2024, Table F.2/F.5). On HUST our windows
differ from the authors' (their ERM 95.0 vs ours 70.9 on 20C), and the quoted numbers use other seeds, code paths and possibly
another selection rule. Here the strongest published methods are re-run with the authors' official code on exactly our data,
seeds and evaluation rule, and combined with MIX (ShiftSim only changes the training data). Post hoc round, added after all
main results were known; reported as such.

## Methods (official code: third_party/dgfd_benchmark/Cross-working condition/{DCORAL,CNN-C,DGNIS}.py, models resnet18_1d.py, losses utils.py)
Chosen because each is the published best on one of our tasks (Table F.2/F.5): DCORAL (5C, 39.45), DGNIS (7C, 56.27),
CNN-C (17C 76.94, 20C 95.21). Every method is run on all four tasks.
Ported loop = the official one, unchanged: official model classes and loss functions imported from the official files; optimizer
re-created each iteration with the official learning rates (DCORAL, CNN-C lr 0.001; DGNIS Glr 0.0001, margin 5) and the
lr / (1 + 10 p)^0.75 schedule, lambda = 2 / (1 + exp(-10 p)) - 1, 5000 iterations, batch 256 shuffled with drop_last, per-window
min-max scaling (official `zscore`), domain label = source index 0..2. DGNIS prediction = the official domain-weighted mix of its
three heads. Only changes: data from our arrays instead of their .mat loader (PU: the same windows; HUST: our windows); seeds 8-15
with a seeded DataLoader instead of their fixed seed 8; deterministic kernels; the target test set is evaluated once after the
last iteration (the official script prints target accuracy every 100 iterations; we never look at it).

## Combination DG + MIX
The MIX copies (one per source window, simulator n mod 4) are added to the training set; each copy keeps the class and the domain
label of the source window it came from, so no official network or loss is changed (DGNIS has exactly three domain heads).
Primary combination per task = the published-best method of that task: 5C DCORAL+MIX, 7C DGNIS+MIX, 17C CNN-C+MIX, 20C CNN-C+MIX.
MIX sets: HUST = the main sets (17C h2,h3,h4,h9; 20C h5-h8); PU = set B on both tasks (the first set written fully under
the final protocol; fixed now, not chosen by results).

## Runs
3 methods x 4 tasks x 8 seeds = 96, plus 4 combinations x 8 seeds = 32. Probabilities: results/predictions/{task}_{method}_s{seed}.npz
with method in {dcoral, cnnc, dgnis, dcoral_mix, dgnis_mix, cnnc_mix}.

## Hypotheses (one-sided; all runs in this round are deterministic, so seeds pair DG and DG+MIX on every task)
Primary (Holm over 4 tasks): D1 (each task) DG+MIX > DG for the task's published-best method. Prediction: met on 5C and 17C,
unsure on 7C and 20C.
Secondary (no correction): DG+MIX vs MIX alone (HUST paired with stored deterministic MIX; PU Welch with stored MIX set B);
each re-run DG method vs ERM (HUST: stored ERM, paired; PU: the deterministic ERM re-run of genaug_tuned.md, paired);
re-run accuracy vs the published value (reproduction check).
Reading: if D1 fails on a task, the paper says that MIX did not add to that DG method there. Whatever the outcome, the re-run
numbers replace the quoted ones as the main DG reference in the paper; the quoted ones stay as a footnote.

## Code
scripts/dg_rerun.py `run [task ...]`, `analyse` (results/summaries/dg_rerun.txt).

Addendum 1 (8 Dec, before any run of this round): after an unexpected shutdown, all remaining work runs in one process at a time,
in this order: (1) each task's published-best method and its +MIX combination, (2) the remaining G2T/ERM re-runs of
genaug_tuned.md, (3) the other two methods. Order only; nothing in the design changes.
Addendum 2 (8 Dec 12:20): two runs stopped with CUDA out-of-memory errors; the run loop now waits and retries on out-of-memory.
Finished runs kept; no result of this round has been looked at. Order as in addendum 1.

## Addendum 3 (2026-12-08 13:00)
The retry of Addendum 2 does not work after a CUDA out-of-memory error, so the process is now restarted after any failure;
finished runs are skipped and one unfinished 20C DGNIS run was discarded. Methods, seeds, settings and analysis unchanged.
