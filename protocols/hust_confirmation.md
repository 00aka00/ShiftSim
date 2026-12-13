*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Protocol: ShiftSim on HUSTbearing (confirmation on a second rig) — written 4 Dec 2026, before any HUST simulator exists

Purpose: the PU results (5C, 7C) were obtained on one rig, with test sets used many times. This is a one-shot confirmation
on a second rig with the recipe frozen from PU.

## Data and tasks
HUSTbearing, windows of scripts/prepare_hust.py (channel X, 9 classes, 800 train / 200 test windows per class and speed; test = last 200
of the record). Tasks of the benchmark where the target is outside the source range (the use case: a new speed beyond the ones
seen), and where plain ERM has room (our ERM, 3 seeds, Dec 1: 64.7 and 68.6; the in-range tasks 18C/19C are at 88.5/96.2):
- 17C: sources 65, 70, 75 Hz -> target 80 Hz
- 20C: sources 70, 75, 80 Hz -> target 65 Hz
Choice made from ERM levels and range position only; no ShiftSim or augmentation arm has ever been run on HUST.
Known exposure: the HUST target test sets were used in Dec 1-2 for methods outside this paper. None of the arms below was
ever tuned on them.

## Simulators
Eight fresh LLM agents (claude-opus-5-5, effort as for PU c9-c16), four per task: 17C_h1-h4, 20C_h5-h8.
TASK.md = PU TASK.md with the HUST rig description (from the Dec 1 HUST task), conditions {set_hz, rpm}; check.py = PU check.py with
9 classes (scripts/hust_confirmation.py `make`, text replacements asserted). Launch prompt = PU c12 prompt plus one sentence forbidding the
shared task-output files (the c7 hole). Two agents at a time.
Isolation while agents work (as for 7C; audit/isolation/isolate_hust.py): all scripts, results, other simulators and target
data are moved out of the project before the first launch and restored after the last agent finishes. This is not a permission barrier.
Exclusion rules (fixed now): an agent whose shift.py fails check.py is dropped (no replacement); an agent shown by its logs to have
read target data or earlier results is excluded and replaced by a fresh agent before any training. Audit of command logs before training.

## Arms (each task; scripts/hust_confirmation.py `run`; recipe = PU: official CNN_1D, 5000 iterations, seeds 8-15)
ERM (x1); G1 naive rpm resampling (x2); G2 generic augmentation (x2; spectral tilt uses fs 25.6 kHz); G2x2 (x3); HMIX phase vocoder /
WSOLA / LPC (x2); HCOMBO = HMIX + G2 (x3); MIX = 4 simulators, window n -> simulator n mod 4 (x2); COMBO = MIX + G2 (x3);
SINGLE each simulator (seeds 8-10). Deterministic cuDNN (see "Statistics").

## Hypotheses
Primary family (4 tests, Holm at 0.05, one-sided):
- P1 17C MIX > ERM      P2 20C MIX > ERM      P3 17C COMBO > G2x2      P4 20C COMBO > G2x2
Predictions: P1, P2 met (PU: 7/7 sets). P3/P4 unsure (7C: +4-5 within drift; 5C: COMBO > G2x2 by +15).
Secondary (reported, no correction): MIX > HMIX, MIX > G1, MIX > G2, COMBO > HCOMBO per task.
Cross-task "safety" summary over the 4 tasks PU 5C, 7C, HUST 17C, 20C: for each arm, the number of tasks where its mean is below ERM.
Prediction: MIX 0 of 4; G2 at least 1 of 4 (5C already).
Reading rules: if P1 and P2 both fail, the paper's claim "MIX never hurts and helps" is withdrawn and the paper reports a failure to
replicate. If P3/P4 fail, the paper claims no advantage over generic augmentation at equal size.

## Statistics
Determinism test (scripts/determinism_check.py, results/summaries/determinism_check.txt, 4 Dec): with cudnn.deterministic, benchmark off and
torch.use_deterministic_algorithms(True, warn_only=True) (adaptive max-pool backward has no deterministic kernel), ERM on PU 5C seed 8 trained
twice gave bit-identical predictions (identical 1.0000, max |dp| 0). Cost: 389-542 s per run instead of ~180 s. The second seed was stopped
before it finished. All HUST trainings use this mode, so every number is re-runnable bit for bit, and arms with the same seed
share the initial weights.
Primary test: one-sided paired t-test over the 8 seeds (pairs = same seed), Holm over the 4 primary tests. Welch and win counts are also
reported. If a re-run of one HUST arm/seed is not bit-identical, pairing is abandoned and Welch is used for all tests (decided now).
PU numbers (non-deterministic, Welch) are reported as they are; they are not re-run in this mode.

## Reporting
All arms, all seeds, including failures; no arm added after seeing HUST results is reported as confirmatory.

## Addendum 1 (4 Dec 2026, after 17C_h1 finished and while 20C_h5 still works; before any HUST training)
- 17C_h1 and 20C_h5 shared a temporary folder. h1 wrote fit.py there; when it ran a script in that folder it received the output of
  h5's script (log-PSD distances between simulated and real windows for 70->75, 75->80, 70->80, 75->70: a few scalars computed from
  80 Hz source data of 20C, i.e. 17C's target condition). h1 said so and moved its scratch work into its own folder (_work/, deleted at the end).
  No waveform, no accuracy, no simulator code of h5 was shown to h1 (transcript checked).
- Rule applied (same as PU c7): 17C_h1 is excluded from the main analysis; a fresh agent 17C_h9 (same TASK.md/check.py, md5 unchanged) replaces it.
  Sensitivity arm, reported but not a hypothesis: MIX/COMBO with h1 instead of h9, and SINGLE h1.
- 20C_h5 is audited for the reverse exposure (h1's outputs contain 65 Hz statistics = 20C's target) once it finishes; same rule.
- Changes for the remaining agents: pairs only from the same task (their scratch outputs then show only data of their own sources); the
  shared temporary folder is emptied between pairs; the launch prompt adds "keep all scratch files inside your folder".
- 20C_h5 audit (transcript, all 49 tool results): every output comes from its own scripts on 70/75/80 Hz data (its sources) or simulated
  70->65 / 75->65 windows; no real 65 Hz statistic, no foreign output. h5 stays in.
- 17C_h9 created with the same TASK.md, check.py and source data as 17C_h2. Temporary files and task outputs of pair 1 moved out of the project.
- 17C h2, h3, h4, h9 finished; audits (transcripts, path/pattern check) show no access outside their folders. Their task outputs (some show
  hold-65 accuracies; 65 Hz is 20C's target) and all five 17C folders were moved out while 20C h6/h7/h8 worked. h6+h7 were launched about
  one minute before the 17C folders were moved; their audits check that they did not touch them in that minute.

## Addendum 2 (4 Dec 2026, after all nine agents finished, before any HUST training or test of them)
- All nine pass check.py (re-run after delivery); TASK.md and check.py unchanged.
- Audits (path/pattern check of every tool call, foreign-name check of every result): h2, h3, h4, h9, h6, h7, h8: no access outside their
  folders (h6/h7 did not touch the 17C folders in the minute before they were parked). h1: see addendum 1 (excluded). h5: clean.
- h8 ran alone; its prompt said "may be shared with other jobs" instead of "one other agent doing the same task". From pair 2 on, the prompt
  added "keep all scratch files inside your folder"; h1/h5 did not have this line.
- Reported by agents, not used for selection: h3 and h9 saw no clear gain in their own hold-out checks (h9 switched its amplitude law off);
  several agents fitted constants on all their source speeds, so their hold-out numbers are optimistic (allowed: source data).
- Main sets: 17C = h2, h3, h4, h9; 20C = h5, h6, h7, h8. Sensitivity: 17C MIX/COMBO with h1 instead of h9 (mixS1, comboS1) and SINGLE h1.
- Training: scripts/hust_confirmation.py run (two processes, one per task; determinism is per process), then `verify` (re-run 17C ERM s8 and MIX s9,
  must be bit-identical), then `analyse`.
