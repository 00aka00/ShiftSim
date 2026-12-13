# Simulator notes
Physics in `shift.py` (each window is processed alone; RNG = seed + window content, so order does not matter):
1. Split: single-sample spikes (inverter/EMI, 4-sample = 16 kHz raster, bursts every ~1225 samples) are separated from the
   mechanical vibration. Their level and the white floor above 13 kHz are nearly identical in load6/7/8 for every bearing, so
   both are kept constant while only the vibration (< ~12.5 kHz) changes with the condition.
2. Shaft-angle time base: r = rpm_from/rpm_to. The window is stretched by r (about 0.5 % slip jitter, random start) with a
   pitch-preserving WSOLA. The extra time goes mainly into the quiet parts between impacts (random sharpness), so ring-down and
   resonance frequencies stay fixed while impact and modulation periods scale. Spike bursts stretch, their raster does not.
3. Speed -> level: background amplitude ~ speed^0.5..1.2, impacts get an extra factor speed^a, a in [-0.1, 0.5], plus a random HF tilt
   (slower roll-over, longer contact). The constant floor is refilled, so SNR falls at 900 rpm.
4. Force: level change per 200 Hz band (dB for 400 -> 1000 N, scaled with log force ratio); it includes the stiffening of the
   3.2 -> 3.4 kHz and 5.75 -> 5.9 kHz modes. Torque: nearly no effect (load6 ~ load8), only a small random gain.
5. Unknown path change: smooth random gain over the mode bands, sd 2.2 dB for 1500 <-> 900 rpm (1.2 dB for a full force step).

Fitted to source data: only FORCE_DB = smoothed median over the 12 bearings of the load8/load7 PSD ratio (floor removed).
NOT fitted: every speed parameter (exponents, tilt, 2.2 dB). No source has another speed, so these are physical priors with
random ranges and could be wrong in size.

Checks: PSD, kurtosis, waveforms and envelope autocorrelation of simulated 900 rpm windows. Class-1 and class-6/11 outer-race
lag moves 836 -> about 1400 samples (= r x 839), white floor preserved; resonance peaks stay in place.
`check.py cnn` (1500 iterations), leave-one-out:
- hold 7: 0.5765 -> 0.7560. Optimistic: FORCE_DB uses load7, the held-out domain. It also ran just before the spike-sign
  fix (which is inactive when the speed does not change).
- hold 8: 0.9814 -> 0.9858 (FORCE_DB uses load8 too; load6 is nearly the same condition, so this mainly shows no harm).
These runs test force/torque shifts only; the speed shift to load9 could not be validated.
