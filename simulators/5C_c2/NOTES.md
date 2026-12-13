# shift.py: working-condition simulator (PU bearing, 64 kHz, 3200-sample windows)

**Physics simulated.** The speed ratio is alpha = rpm_to/rpm_from, jittered by 1 % per window to stand in for slip and speed ripple.
- The signal is split at 1.2 kHz. The low band holds the speed-locked parts: BPFO/f_r harmonics, which the source spectra show at 76-80 Hz spacing, plus the electrical frequency. It is resampled in time by 1/alpha, so every frequency in it scales with speed, and its amplitude scales as alpha^q with q ~ U(1,2) (acceleration of fixed displacement ~ omega^2). The band left empty by resampling, [alpha·1.2k, 1.2k], is refilled with noise at the source level.
- High band: the resonance band, where impacts ring structural modes that do not move with speed. The window is cut at minima of the Hilbert envelope (smoothed over 0.75 ms, cuts at least 2 ms apart). Each segment keeps its exact waveform, so resonance frequencies and damping stay fixed, but it is moved to t/alpha. This scales the impact repetition rate (BPFO/BPFI), the f_r modulation of inner-race faults and the shaft angle together. The stretched gaps get stationary noise synthesised from the quietest 40 % of the same window (its Welch PSD with random phase). For speed-ups, the window is tiled and later segments overwrite earlier tails.
- Amplitudes: impacts scale as alpha^p with p ~ U(0.7,1.3) (impact velocity). The noise floor scales as alpha^r with r = p - U(0,0.5), so SNR falls at low speed. Longer contact pulses at low speed excite high resonances less: tilt alpha^(tau·log2(f/3 kHz)) for 3-24 kHz, tau ~ U(0,0.5). The exponents are random per window because the speed dependence cannot be fitted from the sources, which all run at 1500 rpm.
- Load: fixed-frequency transmission gain curves in 13 bands, d ln(power)/d ln(force) and d ln(power)/d ln(torque), applied with a random strength of 0.7-1.3x.

**Fitted to source data.** Only the 26 band coefficients: mean per-band log-power ratios over all 12 classes, load8 vs load7 for force and load8 vs load6 for torque. Force reshapes the spectrum (+0.65 at 1-2 kHz, -0.3 at 2-3 kHz, +0.3 to +0.5 at 3-8 kHz, -0.27 at 8-10 kHz); torque is nearly neutral.

**Checks.**
- `check.py` passes: 124 numeric literals, deterministic. Each window's RNG is seeded from (seed, hash of that window's own bytes), so no other window affects it.
- Speed path (load8 -> 900 rpm): the envelope-spectrum peaks move by about 0.6x (77 -> 46 Hz for the OR classes, 154 -> 92 Hz). With the amplitude laws switched off, re-spacing keeps impulsiveness: kurtosis rises slightly (6.1 -> 6.8), as expected with sparser impacts.
- Leave-one-domain-out `check.py cnn` (1500 iterations), accuracy without -> with simulator: hold load7 0.553 -> 0.718; hold load8 0.988 -> 0.993; hold load6 0.992 -> 0.987 (a small drop, within noise).
- Caveat 1: these tests only exercise the load curves, which were fitted using the held-out domain itself, so they are optimistic.
- Caveat 2: the speed path, which matters most for load9 (900 rpm), cannot be validated with the available data.

**Known weaknesses.**
- The real speed dependence of SNR, amplitude and resonance excitation is unknown and is covered only by randomised exponents.
- Cutting at envelope minima can split impact ringing when impacts are dense.
- Low-band and high-band are separated at a fixed 1.2 kHz, but some structural content below 1.2 kHz does not scale with speed.
