*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Selecting / combining several LLM-written simulators without target data
(written 2 Dec 2026, after the set A results and before the new chains c3, c4 exist or any arm below
is run; PU tasks 5C and 7C)

Motivation: one LLM-written condition simulator (ShiftSim) can be excellent (5C_c1 46.8, 7C_c2 64.7 vs CNN ERM 35.8 /
50.2) or harmful (5C_c2 28.6). DG forbids looking at target data, so the chain cannot be picked by target accuracy.
We ask whether simple, target-free rules over K = 4 independent simulators (chains c1-c4, same TASK.md, agents isolated
from each other) recover most of the gain reliably.

## Arms (official CNN_1D, benchmark ERM recipe, 5000 iterations, seeds 8, 9, 10; S0 = results/erm_reproduction_pu.csv)
SINGLE_k  CNN on sources + sim_k copies (as ShiftSim S1; c1, c2 re-run so probabilities are kept)
AVG       mean over k of SINGLE_k  (= expected result of using one chain at random; the baseline every rule must beat)
ENS       average of the K SINGLE models' softmax outputs (primary rule: needs no choice)
CSV       cross-simulator validation: V_j = sim_j copies of a fixed stratified 2412-window subset of the sources
          (labels known, no target data). score_k = mean_{j != k} accuracy of SINGLE_k on V_j; use argmax_k (per seed).
PRUNE     ENS without the simulator with the lowest CSV score (per seed)
MIX       one CNN on sources + a mixture copy: source window n is transformed by simulator (n mod K)
ORACLE    best SINGLE_k by test accuracy (reported for reference only, not a method)

## Hypotheses and predictions
M1  ENS > AVG on 5C and on 7C.                         Prediction: met.
M2  CSV > AVG on 5C and on 7C.                         Prediction: met (least sure).
M3  MIX > S0 on 5C and 7C, and MIX >= AVG on both.     Prediction: met.
M4  ENS on 5C >= 39.5 (best published DG method).      Prediction: met.
