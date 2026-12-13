# Speed-change simulator (shift.py) - notes
Physics (speed ratio r = rpm_to/rpm_from, constant slip):
1. Kinematics: window time-compressed by r (FFT resampling): impact rates (BPFO/BPFI/BSF), f_r and cage modulation,
   shaft harmonics all scale together. Extra source samples come from copies shifted by whole shaft periods
   (crossfaded, so the shaft-locked waveform stays continuous); 128-sample margins are cropped off both ends.
2. Fixed transmission path: above ~1 kHz (cosine crossover 0.5-1 kHz) the resampled spectrum is re-shaped so its
   smoothed (300 Hz, wider than fault-line spacing) envelope equals the source window's own envelope: resonances
   stay put while impact spacing follows the new speed. Below 0.5 kHz content stays speed-locked.
3. Amplitudes: >1 kHz level compressed in dB toward a common speed-driven level,
   dL = 0.395*ln(r)/ln(75/65)*(-4.1 dB - L_in): weak signatures (healthy/ball/outer) grow fast, strong impacts
   (inner/combo) slowly. A soft envelope mask (envelope > 2x median = impact) lets impacts grow r^-3 slower than
   the stationary background, so impacts get buried at high speed (kurtosis falls, as in the data).
   Shaft-harmonic band: speed^6 plus extra gain at orders 2-3 (rig resonance ~150-220 Hz), tabulated at 65/70/75 Hz,
   extrapolated at half the end slope. Seeded per-window jitter (+-3 dB LF, +-1 dB HF; seed = f(seed, window hash)).
   Slower targets: empty band above the stretched Nyquist is filled with envelope-shaped noise.
Fitted (class-pooled, 65/70/75 Hz): harmonic levels of orders 1-12 vs speed (exponent, order-2/3 table); class-mean
>1 kHz levels for all 6 domain pairs (2-parameter compression law, rms 2.3 -> 1.4 dB); impact exponent from HF
kurtosis. No per-class parameters.
Checks: per-class band levels, >1 kHz level, HF/LF ratio, kurtosis of simulated 65->75 / 70->75 vs real 75 (HF level
errors mostly < 1.5 dB, 2-8 dB unshifted); envelope-spectrum peaks move to real target rates (outer 230 -> 266 Hz).
CNN leave-one-out (1500 it, GPU run-to-run noise ~+-3 %): hold 75: 0.740 -> 0.773 (first version), 0.799 -> 0.796
(final); hold 70: 0.968 -> 0.946 (final). Main remaining 75 Hz error: ball faults look healthy at high speed.
Caveat: gains were fitted on all three speeds, so the hold-out checks are not fully independent.
