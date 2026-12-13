# Simulator notes
Signal model: x = mechanical vibration + electrical interference (inverter spikes + flat floor).
- Observation (src): above 13 kHz all classes show a flat, spiky floor whose absolute level depends on the bearing but not on
  speed or torque (equal within ~10 % rms in load6/8/9). So it is treated as additive EMI and is kept unchanged.
- Split: STFT Wiener mask, EMI level estimated per 2 ms frame from 13.5-31 kHz; only the vibration part is transformed.
- Speed: the vibration is cut at quiet points; events keep their own time scale (resonances do not move) and are re-placed at
  rpm_from/rpm_to times their spacing. Level ~ rpm^1.9 above 1.3 kHz, rpm^0.6 below 600 Hz.
- Force (no source contrast, from physics): vibration amplitude ~ F^n, n ~ N(0.35, 0.4) per window (1/3 = roughness times Hertz
  stiffness, 1 = full unloading); mode frequencies ~ F^k, k ~ 0.03 +- 0.04 clipped to [0, 1/6] (1/6 = Hertz contact is the only
  spring), applied as a minimum-phase filter A(f/q)/A(f) on the smooth spectral envelope; deeper modulation at shaft scale and
  impact scale (narrower load zone / contact loss). Vibration falls while EMI stays, so SNR falls.
- Slip (<= ~1 %) changes the event rate only when the speed changes too; it is skipped at equal speed (retiming would cost more
  fidelity than the shift is worth).
- Torque: 6 vs 8 differ by 0 dB median, 0.2-1.4 dB scatter; only scatter is simulated.
- Modal gain scatter (smooth random curve per window): 1 dB session drift, + 2 dB for speed, 0.7 dB torque (observed scale),
  3 dB force (assumed). Because the force effect per bearing is unknown, this is partly domain randomisation.
Fitted to source data: speed exponents, their corner frequencies and the scatter sizes (load8 vs load9, 6 vs 8). These fits
used load9, so hold 9 below is not an untouched test of them. The force parameters are not fitted and could not be validated.
Checks: sim 8->9 vs real load9: rms within ~14 % for all classes (most < 10 %), kurtosis mostly lower than real (EMI timing
differs); spectra overlay well. Class 1 low bands and 9->8 are less accurate (real class 1 loses 18 dB near 4 kHz).
CNN hold 9: 0.307 -> 0.682 (earlier variant 0.376 -> 0.650, so the baseline varies between runs); hold 8: 0.973 -> 0.993.
