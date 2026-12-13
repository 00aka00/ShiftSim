# shift.py: speed-change simulator (source-filter model)
**Model.** x = rotor part (shaft harmonics, <1 kHz) + h * e. h is the speed-independent transmission path (structural
resonances); e is the excitation (fault impacts + roughness), timed by the shaft. Speed ratio r = rpm_to/rpm_from (proportional slip).
**Per window** (numpy/scipy only; randomness seeded by `seed` and the window's own samples):
1. FFT crossovers split the window into drift (<30 Hz), rotor (<1 kHz) and resonance (>1 kHz) bands. An order-96 LPC model gives h; inverse filtering gives e.
2. The rotor band and e are time-scaled by r (Catmull-Rom; random start offset; when r>1 needs more than 0.125 s, a periodic extension
   with a 64-sample crossfaded seam is used). This moves shaft harmonics, BPFO/BPFI/BSF impact rates, and AM at f_r and the cage rate.
3. e gets back its broad spectral tilt (300 Hz smoothing, which undoes interpolation losses). It is then re-filtered by the window's own 1/A(z),
   so resonance frequencies and ring-down bandwidths stay fixed while the impact rate changes.
4. Levels follow log A(s) = a1(s-65) + a2(s-65)^2 in set frequency s (clamped to 35-95 Hz), with separate curves for shaft harmonics
   (<300 Hz, tapering to the excitation gain at 1 kHz) and for the stationary and impulsive parts of e (soft mask: envelope >3x median).
5. Random per-window spread covers what 3 speeds cannot pin down. Std per 5 Hz step: 0.25 on log shaft gain, 0.2 on a smooth random
   log-gain curve over 30 Hz-1 kHz, 0.1 on excitation level, 0.15 on impulsive level, 0.4 % on speed.
**Fitted on sources (6 coefficients, mean over classes 0-7 of log band RMS at 65/70/75 Hz).**
- Shaft band: +0.72 then +0.57 per 5 Hz (a1 0.160, a2 -0.003). Resonance band: +0.31 then +0.16 (a1 0.077, a2 -0.003).
- Impulsive slope a1 0.010: chosen by matching class kurtosis. Impacts grow less than background, so kurtosis falls with speed.
**Checks.**
- Synthetic impacts (3 kHz ring-down at 300/s + 64 Hz tone, 65->75 Hz): envelope rate and shaft line move by r; resonance stays at 3 kHz.
- All 6 source->source pairs, class-mean Welch PSD, sim vs real (raw source vs real in brackets):
  high-band shape error 1.71 dB (1.60, near the floor); low-vs-high level error 2.8 dB (3.7); |log kurtosis ratio| 0.16 (0.31).
  LPC order 32 smeared peaks (2.4 dB); order 96 fixed it.
- CNN leave-one-domain-out (1500 iterations, accuracy without -> with simulator):
  - Without step 5: hold 75 gave 0.794 -> 0.793.
  - With step 5: hold 75 gave 0.764 -> 0.840; hold 65 gave 0.677 -> 0.938.
  - The two "without" runs differ by 3 points (GPU nondeterminism), which is the noise level.
