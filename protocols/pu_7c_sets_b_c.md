*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Two fresh sets (B, C) of LLM simulators on 7C
(written 4 Dec 2026, before the folders 7C_c5..c12 exist and before any of these arms is run; known when writing: 5C sets A-D 46.8, 66.2,
72.2, 75.9 vs ERM 39.2; 7C (8 seeds): ERM 47.1, HMIX 49.5, G2 63.8, G2x2 67.0, HCOMBO 64.0, MIX_A 60.1, COMBO_A 71.2)

Why: the 5C gain has been replicated only on 5C. 7C: sources load6, 8, 9; target load7 (1500 rpm, 0.7 Nm, 400 N; a force change).
On 7C generic augmentation G2 is already strong, so "beats ERM" is easy; the hard comparators are G2 (x2 data) and G2x2 (x3 data).

Agents: eight new ones, set B = c5-c8, set C = c9-c12, fixed now. TASK.md and check.py byte-identical to 7C_c1..c4.
Same prompt as 5C_c9-c16 except the folder name. Model claude-opus-5-5. Two at a time; the shared temporary folder is emptied before each pair.
No output is inspected before all eight have finished; none is edited, dropped or replaced after its result is known. A failed check.py is
reported as failed and the MIX uses the rest. An agent stopped by a crash is resumed with a neutral message.
Isolation: while agents work, all scripts, results, other simulators and target data are outside the project
(audit/isolation/isolate_pu_7c_sets_b_c.py). This is not a permission barrier; tool logs are audited.

Arms (scripts/pu_set_a_single_vs_mix.py `train`, 5000 iterations; unpaired Welch and MWU, 8 seeds 8-15, no correction for multiple tests):
MIX_B, MIX_C     window n -> simulator n mod 4 of the set
COMBO_B, COMBO_C sources + MIX + G2 (the same G2 copies as COMBO_A)
SINGLE           c5-c12, seeds 8-10
ERM_NEW, G2X2_NEW  seeds 8-11, same day (drift check; the stored arms stay the reference)

Hypotheses (each for both sets; "met" = mean above and Welch p < 0.05):
E1  MIX > ERM (47.1)                       Prediction: met.
E2  MIX > HMIX (49.5)                      Prediction: met.
E3  MIX > G2 (63.8), same data size        Prediction: not sure; set A was below (60.1).
E4  COMBO > G2x2 (67.0), same data size    Primary. Prediction: met for at least one set (set A: +4.1, Welch 0.035).
E5  COMBO > HCOMBO (64.0)                  Prediction: met.
E6  (size) MIX and COMBO means of sets A, B, C with range and 95 % t-interval over sets (df 2, very wide). No threshold. Set A is reported but its two
    agents c1/c2 had another launch prompt; B and C alone are shown next to it.
Reading: if E4 fails for both sets, the statement for 7C is "the LLM simulators add nothing detectable over generic augmentation at equal data size".
If MIX is the best arm on 5C and COMBO on 7C, no single recipe is claimed; picking per task would be selecting on the test set.

## Addendum 1 (4 Dec 2026, after c5-c8 finished, before any training or test of any of them, before c9-c12 exist)
- c7 reported an isolation breach: on a shared task-output folder it saw a short preview with held-out load7 accuracies of other
  methods (0.78-0.82); its command log and the preview were checked. No target-domain waveform, no simulator code. It says only
  speed-scatter constants changed afterwards, from its own source data.
  The other three agents were not stopped; their logs are audited before training.
- Rule fixed now, before any result: c7 is excluded from the main analysis; a fresh agent c13 (same prompt/folder, launched with c9) takes its
  place in set B, so MIX_B / COMBO_B use c5, c6, c13, c8. Sensitivity arm, reported but not a hypothesis: MIX_B7 / COMBO_B7 = c5, c6, c7, c8 and SINGLE c7.
- The hole was closed before c9/c13 by moving old task outputs and the shared temporary folder out of the project. It was open while
  c5-c8 worked, and in earlier rounds (5C sets A-D), so it is named as a limit for those too.

## Addendum 2 (4 Dec 2026, after all nine agents finished, before any training or test of c5-c13)
- All nine pass check.py; TASK.md and check.py unchanged; shift.py imports only math, zlib, numpy, scipy; no file reading.
- Audit of command logs (inputs and outputs) of the nine: besides c7 (addendum 1), c10 ran the wildcard `tasks/*.output` (grep "held-out") four times;
  at that time old outputs had already been moved out and only c10's and c11's own source-domain check outputs could match; no foreign text appears in the
  returned output of c10. c10 stays in. c13 changed into the tasks folder and read only its own two files. No other agent used a wildcard on that folder
  (checked by pattern search, also for 5C c3-c16; not proof; 5C c1/c2 were not covered by this search).
- Protocol slips reported by agents: c5 counted 6 trainings as 4 runs (2 check runs plus 2 own trainings); c13 overlapped two trainings and stopped a fifth launch;
  c11, c12, c9, c10 chose spreads or versions on their own hold-9 numbers (source data, allowed); all say the force model is unvalidated prior.
- Main sets: B = c5, c6, c13, c8; C = c9-c12. Sensitivity B7 = c5, c6, c7, c8 (MIX_B7, COMBO_B7, 8 seeds each) and SINGLE c7, c13.
