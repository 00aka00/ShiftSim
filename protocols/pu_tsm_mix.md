*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# Control: off-the-shelf resonance-preserving simulators (no LLM-designed physics)
(written 2 Dec 2026, before any arm below is run; after all results so far were seen)

Question: MIX beats ERM on 5C and COMBO beats G2x2 on 7C. This control asks whether LLM-written physics is needed, or whether
any standard resonance-preserving speed change is enough.

## Limits stated in advance
- The code is written after reading the NOTES of the LLM simulators (two of
  which, 5C_c4 and 7C_c4, themselves use WSOLA). It is not an independent human expert's simulator. To limit designer
  freedom only textbook signal-processing algorithms are used, with parameters fixed below once and never tuned.
- They model only the speed change, use no source-data fitting and no randomness. For a source already at the target rpm
  they are the identity (in 7C only load9 changes). LLM simulators additionally fit band curves on the sources, model
  force, and randomise parameters. A gap can come from any of these, so a win for MIX is not proof that "LLM design" is
  what matters; a tie or loss for MIX is strong evidence that it is not needed.
- Test sets were already used for all earlier arms.

## Simulators (r = rpm_to / rpm_from; if more input is needed the window is tiled with a 128-sample crossfade)
HPV    phase vocoder time-stretch, STFT 256 / hop 64 (Hann)
HWSOLA WSOLA, frame 256, hop 128, search +-64
HLPC   AR(32) autocorrelation LPC; residual resampled in time by r (cubic), re-synthesised with the same AR filter
HMIX   source window n goes to simulator n mod 3 (as MIX uses n mod 4); training data x2
HCOMBO sources + HMIX copy + one G2 copy; training data x3 (as COMBO)

Runs: HMIX and HCOMBO seeds 8-15; HPV, HWSOLA, HLPC seeds 8-10; both tasks; scripts/pu_set_a_single_vs_mix.py `train`, 5000 iterations.
Simulators are checked only on synthetic impact trains and on source windows, never on target data.

## Hypotheses (mean of 8 seeds; unpaired tests)
H1  MIX > HMIX on 5C.         Prediction: met (low confidence).
H2  HMIX > ERM on 5C.         Prediction: met (low confidence).
H3  COMBO > HCOMBO on 7C.     Prediction: met (low confidence; only load9 differs from a duplicate).
H4  HMIX > G1 on 5C.          Prediction: met.
If H1 is not met, we cannot claim an LLM is needed for the 5C gain.
