# shift.py: physics simulator of a working-condition change (PU 6203 bearing)
**Signal model** (per window): broadband EMI/sensor floor + mechanical HF (1-16 kHz) + mechanical LF (<1 kHz).
- **Floor:** does not depend on the condition. It is spiky (kurtosis 10-19 at 13-31 kHz) and has the same level in load6/8/9, with a different level per class/recording. It is kept as recorded at 16-32 kHz. Below 16 kHz it is rebuilt by shifting the 16-32 kHz STFT bins down by 16 kHz, which is phase-exact at hop 64. The EMI spikes therefore keep their timing and stay broadband.
- **Separation:** STFT power subtraction against a floor level estimated per frame (median over 16-30 kHz). Only bins well above the floor count as mechanical. HF is split into impacts and continuous noise using envelope/median > 2.
### Speed
- Impact segments are cut at envelope minima, about one BPFI period long. They are re-placed at t*rpm_from/rpm_to, so the structural resonances and their ringing do not move and only the repetition rate scales.
- The LF tones are time-rescaled, so their frequencies follow rpm.
- Amplitudes: impacts ~ rpm^2.0, continuous HF ~ rpm^1.75, LF ~ rpm^0.8.
### Torque
fitted exponent is about 0 (load6 vs load8 band levels agree within a few %), so it is ignored.
### Radial force (physics prior, NOT fitted; no source pair differs in force)
- Impact force ~ ball load, Q_max ~ 5 F_r / Z. Impacts are scaled by (F1/F0)^b_i with b_i ~ U(0.6, 1.4).
- Rolling noise is scaled by (F1/F0)^b_c with b_c ~ U(0.2, 1.0). LF is scaled by (F1/F0)^0.5.
- Lower load means a narrower load zone, so the existing shaft-rate envelope modulation (IR) is mildly sharpened.
- Lower load means more slip: the impact rate is lowered by up to 3% per unit log force ratio.
- The floor is always kept, so the SNR follows the mechanical level (as seen at 900 rpm, where the EMI spikes dominate the kurtosis). Randomness is seeded per window from the seed and the window content.
### Fitted to source data
- Speed exponents from floor-subtracted band rms, load8 vs load9: HF 1.9-2.3 for all 12 classes, LF about 0.8. Refined by a grid search that matches band shares, kurtosis and min-max std of simulated vs real windows in both directions (8->9 and 9->8).
- Torque exponent from load6 vs load8.
### Checks
- The 8->9 statistic error fell from 0.51 (no transform) to 0.20. It was 0.42 before the spiky floor was modelled.
- The identity transform reproduces the source statistics.
- `check.py cnn --hold 9`: CNN 0.322 without the simulator, 0.527 with it. That run used the same speed and floor code; force changes and slip are inactive there.
- A hold-8 run ended without printing a result (shared GPU) and was not repeated. The force model cannot be checked on the sources.
