*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Control: MIX gain from LLM-written physics vs generic augmentation
(written 2 Dec 2026, after the first ShiftSim (MIX) result, before any control arm is run;
PU tasks 5C and 7C, seeds 8-15, official CNN_1D, benchmark ERM recipe, 5000 iterations)

All arms add exactly one augmented copy of every source window (training set doubled), as MIX does.
G1 naive   no-LLM "textbook" condition shift: each source window is resampled in time by the rpm ratio to the target
           condition (y(t) = x(t * rpm_to/rpm_from); everything, including resonances, moves with speed; no amplitude,
           noise or force model). Uses the same condition metadata the LLM simulators get. For source windows
           already at the target rpm it is the identity.
G2 generic standard condition-agnostic augmentation, per window: random time-stretch factor exp(U(ln 0.6, ln 1/0.6)),
           random crop, additive Gaussian noise at SNR U(5, 30) dB, random spectral tilt (f / 1 kHz)^a, a ~ U(-0.5, 0.5).
MIX        (already run) 4 LLM-written simulators, each source window transformed by one of them.
ERM        (already run) no augmentation.

## Hypotheses and predictions (8 seeds, paired by seed)
C1  MIX > G2 on 5C and on 7C (mean of 8 seeds).    Prediction: met.
C2  MIX > G1 on 5C and on 7C.                        Prediction: met on 5C (G1 moves resonances); on 7C less sure.
C3  G2 > ERM on 5C (generic augmentation alone helps). Prediction: met, but by less than MIX.
If C1 fails, the MIX gain is mostly generic augmentation and cannot be credited to the LLM's physics.

## Addendum (written 2 Dec 2026 after C1-C3 were evaluated, before the COMBO arm is run)
COMBO  sources + MIX copies (4 LLM simulators) + G2 generic copies (training set tripled; same 5000 iterations,
       batches drawn uniformly from the union). Seeds 8-15.
K1  COMBO > MIX on 7C.                                   Prediction: met.
K2  COMBO > G2 on 5C.                                    Prediction: met.
K3  COMBO >= max(MIX, G2) - 1 point on both 5C and 7C.   Prediction: met (least sure; G2 hurts on 5C).

## Addendum 2 (2 Dec 2026, after COMBO was seen: 5C 38.8, 7C 71.2; K1, K2 met, K3 not met; before the arms below are run)
G2x2   sources + two independent G2 copies (same tripled size as COMBO, no LLM), seeds 8-15.
K4     COMBO > G2x2 on 7C (LLM physics adds something beyond more generic copies).   No prediction.
ERM8   ERM seeds 8-10 re-run with scripts/pu_set_a_single_vs_mix.py `train`: the earlier ERM rows for seeds 8-10 came from a different
       script (results/erm_reproduction_pu.csv), so the pairing by seed and the ERM baseline mixed two code paths.
REPEAT 5C ERM seed 11 and 5C SINGLE_c1 seed 8, each re-run with identical code and seed, plus SINGLE_c1 seed 8 with the
       original check.py train_cnn: tests the so far untested claim that 27.1 vs 47.1 is GPU non-determinism.
