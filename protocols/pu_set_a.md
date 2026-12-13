*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# LLM-written working-condition simulator as a scaffold ("the LLM writes the shift, data trains the model")
(written 1 Dec 2026, before any agent run of this arm; PU tasks 5C and 7C, chains c1, c2)

Idea: no source domain shows the shift that matters (5C: speed 1500 -> 900 rpm; 7C: radial force 1000 -> 400 N).
The LLM writes a physics simulator of the working-condition change, transform(X, from_cond, to_cond) -> windows as they would look under the target condition
(impact repetition rate scales with rpm, resonances stay fixed in Hz, amplitude/SNR change with speed and load, ...).
The benchmark's own CNN is then trained, with its own recipe, on the real sources plus the simulated target-condition
copies. If it works, the scaffold helps any model (it is model-agnostic) and needs only the target's nominal condition
(which DG allows: the condition is known metadata, the target data is not).

## Agent deliverable (scripts/pu_agents_set_a.py make)
`shift.py`: `transform(X, from_cond, to_cond, seed) -> ndarray (n, 3200) float32`; X raw source windows of one
domain, conds = dicts (rpm, torque_nm, force_n); per-window, deterministic given seed, numpy/scipy only, no files.
`check.py` validates and offers `check.py cnn --hold k`: trains the official CNN (benchmark recipe, 1500 iterations)
on the other sources with and without their transformed copies toward load k's condition, reports load k accuracy.

## Arms (target = hidden test of the unseen domain; benchmark CNN, ERM recipe, 5000 iterations, seeds 8, 9, 10)
S0  CNN ERM on sources (our reproduction, results/erm_reproduction_pu.csv).
S1  CNN ERM on sources + transform(each source -> target condition, seed 0) (training set doubled; batches drawn from
    the union).
## Hypotheses and predictions
R1  S1 > S0 on 5C (mean of seeds, per chain and mean of chains).   Prediction: met.
R2  S1 > S0 on 7C.                                                  Prediction: met, smaller gain.
R3  S1 on 5C >= 39.5 (best published DG method on 5C).             Prediction: met.
