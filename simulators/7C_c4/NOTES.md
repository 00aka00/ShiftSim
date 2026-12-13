# shift.py: working-condition simulator for PU 6203 vibration (per window, numpy/scipy only)
Physics simulated:
1. White acquisition floor (estimated per window, 20-31 kHz) is class-specific but condition-independent in the
   sources, so it is removed by spectral subtraction and re-added fresh at the original level: fault energy
   changes therefore change the SNR, as on the rig.
2. Speed: WSOLA time-scaling (4 ms Hann grains, correlation-aligned) by r = rpm_to/rpm_from. Impact repetition
   (BPFO/BPFI...) and f_r modulation follow the speed; resonance ringing inside each grain keeps its frequency;
   slow shaft harmonics (period >> grain) are resampled. Windows that must be extended are looped at the lag
   where the impact envelope best repeats. Rolling slip 1 % * sqrt(1000 N / F) (more at light load) + 0.6 % jitter.
3. Energy (STFT, 2 ms frames), split into the stationary part (per-frequency median over time) and the transient
   impact excess: stationary ~ rpm^e(f), impacts ~ rpm^(a e(f)), a ~ U(0.3,1). Radial force (Hertz: impact force
   ~ ball load ~ F): stationary ~ F^(b e(f)/1.75), b ~ U(0.2,0.8); impacts ~ F^(c e(f)/1.75), c ~ U(0.4,1). Torque: none.
4. Load zone: lower force narrows it, so the f_r amplitude modulation already in the 1-12 kHz envelope (inner-race
   faults) is deepened by ~1.5(1-(F1/F0)^(1/3)) (flattened when force rises); fixed outer-race faults have none.
Fitted to sources: e(f) = 0.3 below 0.4 kHz, ramp to 1.75 at 1.2 kHz, 1.75 to 12 kHz, ramp to 0 at 16 kHz, from
noise-subtracted band amplitude ratios load9/load8 (median of 12 classes); load6/load8 ratios are 1.00 +- 0.02, so
torque exponent = 0. Envelope percentiles gave the split: background p50 scales ~0.42 for 1500->900 rpm, peak events
only 0.4-0.85. Force constants are physics priors (force is not observable in the sources), so they are randomized.
Checks: check.py passes. Band amplitudes, kurtosis and envelope BPFO/BPFI peaks of load8->900 rpm and load9->1500 rpm
simulations were compared with the real windows: bands within ~30 %, fault-order peaks kept. Weak spot: load9 has
isolated large events (kurtosis ~20 in classes 2,4,7,8) that 900->1500 copies keep too much of (kurtosis 10-14 vs 3-5).
CNN leave-one-out (1500 iters): hold load9 0.311 -> 0.485 with simulator; hold load8 0.987 -> 0.927 (sources 6 and 9;
the drop is most likely from the 900->1500 copies).
