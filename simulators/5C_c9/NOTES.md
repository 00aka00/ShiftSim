Simulator of a working-condition change (shift.py: transform).

What it does per window:
1. Split off the electrical part: isolated one-sample spikes (matching pursuit above 12.5 kHz) and the white floor. Bursts at
   ~1227 / 94-sample lags were identical in all 12 classes and 3 loads, so treated as electrical: time axis kept; amplitude not scaled
   (only jittered). ASSUMPTION: that it stays so at another speed cannot be seen in the sources (all 1500 rpm).
2. Speed: event-synchronous WSOLA stretch. Impacts (envelope peaks) move to e * rpm_from / rpm_to; unit slope around each
   impact keeps resonance frequency and ring-down; only the gaps stretch. IR modulation at f_r follows automatically. +-1 % slip.
3. Below 900 Hz, 50/50 per window: frequencies kept (structural) or whole shape dilated (kinematic dent pulse); sources cannot tell.
4. Amplitude ~ speed^p, p ~ U(0.4, 1.5), plus a random HF tilt (longer contact pulses) and a random smooth EQ. These ranges are
   PRIORS, not fitted: no source pair differs in speed. The lost floor below 12.5 kHz is refilled with noise.
5. Force: modes in 2.4-6.9 kHz move as F^0.045; amplitude exponents per frequency. Torque: no effect modelled (load6 ~ load8).

Fitted to source data (by eye from class-mean PSDs and band energies, load7 vs load6/8): WARP_EXP, KNOT_A, band edges, event thresholds.
load7 was used for this fit, so the hold-7 check below is NOT a clean held-out test of the force constants.

Checks: PSD / waveform plots of 8->9 and 7->8 copies; odd condition pairs give finite output; check.py passes.
CNN hold-outs (1500 it): first version (WARP_EXP 0.055, narrower priors) hold 7: 0.5936 -> 0.7224; final version hold 7: 0.5144 -> 0.7355;
final hold 8: 0.9822 -> 0.9408 (worse). The no-simulator hold-7 baseline moved 0.08 between two runs, so training noise is about that size:
the two versions cannot be ranked, and the hold-8 loss may be noise or real. hold 6 not run. None of these tests the speed change.
