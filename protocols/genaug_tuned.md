*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Protocol: generic augmentation tuned with the same source-side check as the agents (G2T) — written 7 Dec 2026, before any G2T run

Why: G2 used fixed, untuned settings while the LLM agents could check their simulators on held-out source conditions. This round gives generic augmentation the same
information: its setting is chosen by a leave-one-source-condition-out (LOSO) check, never by target data. This is a new,
post hoc control added after all main results were known; it is reported as such, not as part of the pre-specified HUST
confirmation.

## Candidates (G2 with the stretch range varied; tilt and noise as in G2)
Time-stretch factor log-uniform in [1/s, s] with s in {1.05, 1.15, 1.35, 1.667}; s = 1.667 is the existing G2 (0.6 .. 1/0.6).
Spectral tilt (f/1 kHz)^u, u ~ U(-0.5, 0.5); white noise 5-30 dB SNR; random start offset — unchanged. Sampling rate per rig
(64 kHz PU, 25.6 kHz HUST) as in G2. Plus the option NONE (no augmentation = ERM).

## Selection (source data only)
For each task and each held-out source condition h (3 per task): train the CNN on the other two sources (+ one candidate copy of
each of their windows, x2) with the ERM recipe at 1500 iterations (as the agents' check.py), seed 1, deterministic kernels; test on
the test windows of h. NONE = same without copies. Score of a candidate = mean accuracy over the 3 held-out conditions.
Choose the highest score; ties (within 0.1 points) go to the smaller change, NONE first. 5 options x 3 held-out x 4 tasks = 60 runs.
Note: on PU 5C the held-out sources differ in torque/force, not speed; on 7C in speed/torque, not force — the same limit the agents had.
The candidates get 15 checks per task; the agents had at most 4, so this favours the baseline.

## Final runs
G2T = the chosen option, x2, seeds 8-15, 5000 iterations, deterministic kernels, generic seeds 1000 + source index (as G2).
If NONE is chosen, G2T = ERM (stored runs). If s = 1.667 is chosen on HUST, G2T = stored G2 (identical code and determinism).
PU: because stored PU runs were non-deterministic, ERM is also re-run in this round (seeds 8-15, deterministic) as a same-day reference.

## Hypotheses (one-sided; HUST paired t over seeds, PU Welch)
Primary (Holm over 2): Q1 17C MIX > G2T; Q2 20C MIX > G2T.   Prediction: both met.
Secondary (no correction): per task G2T vs ERM (whether source tuning rescues generic augmentation); PU: MIX (each set) vs G2T, and
G2T vs the same-day ERM re-run. Descriptive: whether the LOSO score ranks the candidates as their target accuracy would (only the
chosen candidate is trained on the target, so this is judged only for the chosen one vs NONE).
Reading: if MIX does not beat G2T on HUST, the paper says generic augmentation tuned on sources matches the LLM simulators there.

## Code / logs
scripts/genaug_tuned.py `select` (LOSO, writes results/genaug_tuned_selection_<task>.json), `run` (final), `analyse`
(results/summaries/genaug_tuned.txt). Probabilities in results/predictions as {task}_g2t_s{seed}.npz and PU {task}_ermdet_s{seed}.npz.

Addendum 1 (7 Dec, before any result): the first `select` launch was stopped during its first run because two processes would have
overwritten one shared JSON; each task now writes results/genaug_tuned_selection_{task}.json. No LOSO or target result existed. Nothing else changed.

Addendum 2 (8 Dec, no change to design): an unexpected shutdown stopped two training processes. Finished runs are kept; the
remaining runs continue in one process at a time. Selected settings (from source data only):
5C s=1.05, 7C NONE, 17C NONE, 20C s=1.15.
