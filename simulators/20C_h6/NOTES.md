# Speed-change simulator (shift.py)

Model: source-filter. Vibration = speed-locked excitation (shaft harmonics, impact trains at BPFO/BPFI/BSF,
AM at f_r / cage rate) passed through a fixed structural path (resonances) and a fixed DAQ anti-alias filter.
1. Time-scale each window by rho = rpm_to/rpm_from (band-limited FFT interpolation on a mirror-extended copy,
   random crop offset). All rates, sidebands and modulation periods move by rho (checked: BPFI envelope line of
   inner_medium 376 Hz at 70 Hz -> 352/400/432 Hz when sent to 65/75/80 Hz, expected 349/403/430).
2. Above ~1 kHz, multiply by the ratio of 200 Hz-smoothed magnitude spectra (original / time-scaled): the
   resonance envelope stays at its original frequencies while the fine line spacing keeps the new rates.
3. Above 0.78 Nyquist (anti-alias roll-off, and the band emptied when compressing) keep the original content.
4. Amplitude law gain rho**beta(f): beta = 5 below 0.5 kHz, ramp to 1 at 0.9 kHz and above. The low-band
   exponent is jittered per window (sd 2.5, clipped 1..10), because its growth differs between classes/mountings.
5. Slip / speed uncertainty: rho jittered by 0.3 % per window. Everything is seeded, per-window, numpy only.

Fitted to source data (70/75/80 Hz), only a few numbers:
- Resonances do not move: log-PSD above 1.5 kHz correlates 0.85-0.98 between 70 and 80 Hz at the same
  frequency, only 0.2-0.78 after scaling frequency by 80/70.
- Below 1 kHz RMS (shaft harmonics) grows ~speed^6.5 while >1 kHz RMS grows ~speed^1-4; high-pass kurtosis
  is nearly speed-invariant, so the higher kurtosis at low speed comes from the weaker low band, not from
  stronger impacts (no impulse compander was kept). beta(f) taken from per-band residuals of the
  time-scaled-only simulation against the real domain (median over the 6 directed source pairs).
Checks: check.py passes; class-mean normalised log-PSD and kurtosis compared against held-out domains;
check.py cnn --hold 70 (75+80 -> 70, the downward shift most like 70 -> 65): see results below.
Results (check.py cnn, 1500 iters): hold 70: 0.754 -> 0.826 (low-band jitter sd 1.5), 0.766 -> 0.847 (final, sd 2.5);
hold 80 (upward shift, final): 0.426 -> 0.648.
