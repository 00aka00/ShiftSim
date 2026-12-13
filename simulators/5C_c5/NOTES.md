# Source-filter working-condition simulator
- Split: window = vibration v (<14 kHz) + electrical interference e (1 ms local Wiener filter, noise level read at 15-32 kHz).
  The flat, bursty, spiky floor (11-60 % of rms) has a class-specific level that barely moves with load or torque and a burst
  pattern (18.4/19.9 ms) that is not a multiple of a shaft rate. It shifts a little with torque, so it may be drive-related;
  ASSUMPTION: independent of speed. e keeps level (+-10 %) and timing while v weakens, so SNR falls at low speed.
- Speed: per-window AR(160) model = transmission path / resonances (unchanged). Its residual = excitation, re-timed by
  to_rpm/from_rpm with a monotone time map: impacts keep their shape, lulls stretch; splices are WSOLA-aligned and
  power-preserving. Impact spacing and f_r modulation scale; ring-down and modes stay. Same speed: exact split v + e = x.
- Amplitude: v ~ speed^p, p ~ U(0.8,1.6) per window, small random tilt. ASSUMED, not fittable (all sources run at 1500 rpm).
- Force: dB gain table (26 knots) for 400->1000 N (contact stiffening moves modes up), scaled by log(F2/F1)/log(2.5).
- Torque: none; load6 vs load8 differ by <1 dB in the class median (single classes up to ~5 dB in some bands).
- Random smooth mode gains (1.5 dB std) when speed or force changes. Sensor offset kept.
Fitted to source: only the force table (rounded by hand from load8/load7 class medians/means). It saw all domains, so holding
out load7 or load8 is NOT blind for force. Nothing about speed (the actual target shift) could be fitted or tested.
Checks (final code): identity is exact; outer-race impact period 13.1 -> 21.9 ms at 900 rpm (theory 21.9), 9.6 at 2000 (9.8);
PSD overlays show resonance peaks stay in place at 900 rpm.
CNN, 1500 iterations (4 runs; the same baseline varies by ~1 point between runs):
  hold 7, first version 0.614 -> 0.760;  hold 7, final code 0.601 -> 0.798
  hold 8, first version 0.996 -> 0.909 (worse);  after removing a random time roll of e 0.997 -> 0.974 (still slightly worse)
  hold 8 was not repeated after the exact-split fix; hold 6 not run. The roll removal was chosen after seeing hold 8 and a
  CPU log-spectrum + logistic-regression ablation (force table helps, mode gains help slightly, roll hurts on 7->8, 8->7).
