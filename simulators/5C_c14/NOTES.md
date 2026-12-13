# Physics simulated
- Record = mechanical part + electrical interference. In every source the band above 14 kHz is a white, bursty interference:
  spike grid ~94.3 samples, burst period 1225.5 samples (52.2 Hz, not a shaft multiple), level equal (within ~10 %) at all
  torques/forces for a given class. Its PSD extends flat down to low frequency, so it is split off by an STFT Wiener gain
  whose noise level is the instantaneous PSD above 14 kHz.
- Speed (s = rpm1/rpm2): kinematics are stretched by s, resonances and ring-down are not (WSOLA along an event-aware time map:
  local rate ~1 while an impact rings, the surplus goes into the gaps). In 35 % of windows instead a uniform stretch, with content
  < 1.1 kHz resampled (slow spall-traverse pulse whose frequency follows speed). Mechanical gain ~ speed^1.2 (random +-0.25) with
  a small extra loss at high frequency and a random band gain. Interference keeps its level (lower SNR at 900 rpm); its burst
  timing is unchanged in 70 % of windows, stretched in 30 %.
- Force: per-band gain (F2/F1)^e, resonances above ~2 kHz move as (F2/F1)^0.043. Torque: almost no effect (0.02 exponent spread).
# Fitted / assumed
- Fitted by eye on load7 vs load8: E_FORCE, K_RES (3160->3300, 5660->5900 Hz); E_SPREAD from the spread over classes.
- NOT fitted, because no source has another speed: speed exponent, HF tilt, the 35 % / 30 % mixture weights. They are assumptions.
# Checks
- 1500->900 on load8: envelope-autocorrelation peak moves from BPFO lag 837 to 1395 (class 1: 0.90 -> 0.71, class 6: 0.66 -> 0.56);
  BPFI peaks are weak in this data (about 0.1) and become weaker. Spectral peaks stay put, HF floor is preserved.
- cnn --hold, 1500 iterations, 3 runs, every run listed:
  hold 7, first version: 0.4951 without, 0.6695 with. Afterwards only the split changed (3x3 smoothing + over-subtraction 1.8,
  because the floor at 10-14 kHz sagged).  hold 7, final: 0.5667 without, 0.7028 with.  hold 8, final: 0.9953 without, 0.9119 with (WORSE).
- Caveats: (1) the hold-7 baseline does not depend on shift.py and has a fixed seed, yet changed 0.495 -> 0.567, so differences of
  ~0.07 are within training noise. (2) hold 7 and hold 8 are optimistic: the force constants were fitted on load7 and load8
  themselves. (3) hold 8 loses ~8 points; cause not investigated (guess: the 7->8 copies carry too much random gain, and 6 is almost 8).
  (4) No check at all exists for the speed change, which is the main part of the target shift.
