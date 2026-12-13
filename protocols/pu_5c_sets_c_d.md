*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Two more sets of LLM simulators (C, D) on 5C
(written 3 Dec 2026, before the folders 5C_c9..c16 exist and before any set-C/D arm is run; after the results of sets A and
B were seen: ERM 39.2, HMIX 30.1, MIX_A 46.8, MIX_B 66.2)

Why: MIX is 46.8 for set A and 66.2 for set B; n = 2 sets says nothing about how large the gain usually is.

Agents: eight new ones, set C = c9-c12, set D = c13-c16, fixed now. Same TASK.md and check.py (byte-identical to c1), same model,
same prompt except the folder name and "one other agent" instead of "three other agents" (they now run two at a time instead of
four). No output is inspected before all eight have finished; none is edited, dropped or replaced after its result is known.
A chain that fails check.py is reported as failed and the MIX uses the rest. An agent stopped by a crash is resumed with a
neutral message.
Isolation (stricter than for A and B): while agents work, every load9 file, all earlier simulators, predictions and result and
protocol files are moved out of the project (audit/isolation/isolate_pu_5c_sets_c_d.py). This is not a permission barrier; tool logs are audited.
If C and D drop to set A's level or below, better isolation is one possible reason and will be named as such.

Arms (scripts/pu_set_a_single_vs_mix.py `train`, 5000 iterations):
MIX_C, MIX_D   window n -> simulator n mod 4 of the set, seeds 8-15
SINGLE         c9-c16, seeds 8-10
ERM_NEW        ERM, seeds 8-11, same day (drift check; the stored ERM stays the reference)

Hypotheses (mean of 8 seeds; unpaired Welch and MWU; no correction for multiple tests):
D1  MIX_C > ERM and MIX_D > ERM (39.2): both means above and Welch p < 0.05 each.   Prediction: both met.
D2  MIX_C > HMIX and MIX_D > HMIX (30.1), same criterion.                            Prediction: both met.
D3  The size: mean of the four set means and its 95 % t-interval over sets (df 3), and the range. No threshold.
    Set A and B were already seen when this was written; the mean of C and D alone is reported next to the mean of all four.
D4  (exploratory) Simulators that separate narrow-band/electrical interference from the bearing vibration (code keeps
    stationary tonal or supply-line components unshifted in frequency while the bearing part moves; a plain noise floor does not count) have
    higher single-simulator accuracy than those that do not. Labels for c9-c16 are written to results/pu_5c_sets_c_d_labels.json from the
    code alone before any of them is trained; test on c9-c16 only.

Reading: if D1 fails for either set, the statement "MIX of LLM simulators beats ERM on 5C" becomes "in x of 4 sets".

## Addendum (3 Dec 2026, after all eight agents finished, before any of c9-c16 was trained or tested)
- All eight pass check.py; TASK.md and check.py are unchanged. None reads a file (imports: numpy, scipy, math, zlib).
- D4 has no contrast group (results/pu_5c_sets_c_d_labels.json: all eight true) and is not testable within c9-c16. Post-hoc wording of the same
  idea, still before training: if separating electrical interference is what made set B good, the mean single-simulator accuracy of
  C and D should be near B (60.6) and clearly above A (32.0). This is a between-set comparison, confounded with everything else that differs.
- Rule deviations reported by agents: c11, c12, c15 had two CNN self-checks overlapping. Agents running at the same time shared one temporary
  folder, so plot files with the same name (c13/c14) may have been overwritten; no agent was seen reading another agent's shift.py.
