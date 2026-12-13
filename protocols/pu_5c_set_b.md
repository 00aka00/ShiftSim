*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Replication of MIX on 5C with a fresh set of LLM simulators (set B)
(written 3 Dec 2026, before the folders 5C_c5..c8 exist and before any set-B arm is run; after the 5C part of
scripts/pu_tsm_mix.py was seen: MIX 46.8, HMIX 30.1, ERM 39.2)

Why: all MIX results use one set of four simulators (c1-c4, set A). Set A's singles range 21.5-45.2 on 5C and only c1 is good, so
the MIX gain may be luck of the draw of one simulator.

Set B: four new agents c5-c8, same TASK.md and check.py as c1 (copied byte for byte), same agent prompt as c3/c4, isolated
from each other and from all earlier results. No agent output is inspected, edited or dropped; a chain that fails check.py
is reported as failed and the MIX uses the rest.

Arms (official CNN_1D, scripts/pu_set_a_single_vs_mix.py `train`, 5000 iterations):
MIX_B    sources + one copy, window n -> simulator n mod 4 of c5-c8, seeds 8-15
SINGLE   c5, c6, c7, c8, seeds 8-10
MIX_AB   window n -> simulator n mod 8 of c1-c8, seeds 8-15 (exploratory, no hypothesis)
Stored and reused: ERM, MIX (set A), HMIX, seeds 8-15.

Hypotheses (mean of 8 seeds, unpaired tests, no correction for multiple tests):
B1  MIX_B > ERM on 5C (39.2).        Prediction: none (a coin flip).
B2  MIX_B > HMIX on 5C (30.1).       Prediction: met.
B3  MIX_B >= MIX_A - 5 (41.8).       Prediction: none.
If B1 fails, the claim "MIX of LLM simulators beats ERM on 5C" does not replicate at the level of simulator sets and will
be reported as such. Two sets (n = 2) still do not give a confidence interval over simulator draws.
