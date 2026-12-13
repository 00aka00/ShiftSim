# Speed-change simulator (shift.py)

Physics: a window is split by zero-phase FFT masks into VLF (<30 Hz drift), LF (30-800 Hz, shaft-locked
harmonics) and HF (>800 Hz, bearing impacts ringing the rig's resonances), with r = rpm_to / rpm_from.
- LF: all frequencies scale with speed -> cubic-spline resampling of the time axis by r.
- HF: impact repetition rate and f_r / cage modulation scale, resonance (carrier) frequencies do not ->
  pitch-preserving time-scale modification (WSOLA, 32-sample grains, +-8 sample alignment) by 1/r.
- Fixed transmission path: the smoothed (0.5 kHz above 1 kHz, 56 Hz below) spectral envelope of the result is
  reset to the input's envelope (frequency-scaled for LF) times speed gains. This also removes WSOLA splice
  noise, fills the LF/HF crossover and keeps the DAQ anti-alias roll-off above ~11 kHz.
- Speed gains (power ~ r^e): e = 14 (LF), 5.5 (HF), 3 (VLF). So at lower speed the shaft-rate content
  shrinks relative to the impacts and windows get more impulsive, as seen in the sources.
- Augmentation per window (deterministic from window content + seed): random start offset, +-1 % speed
  ratio jitter (slip), 25 % jitter of the exponents (uncertainty when extrapolating to 65 Hz).

Fitted to source data: only the three exponents. Start: median over classes of the log band-power vs
log-speed slopes over 70/75/80 Hz (LF ~12-15, HF ~3-8, VLF ~3). Then a small grid over (e_LF, e_HF), judged by
per-class waveform statistics (kurtosis, crest, <700 Hz power share, spectral centroid, min-max std) of
transformed vs real windows for all six source pairs. I also checked that resonances stay put (log-PSD
correlation 70 vs 80 is 0.91-0.99 unscaled, 0.70-0.81 frequency-scaled) and that the inner-race envelope
peak moves to 5.43 f_r of the target speed.
Pitfalls fixed along the way: a half-grain misalignment between LF and HF, rectangular-window leakage in the
envelope estimate, and log-domain smoothing, which lost HF energy on line spectra.
check.py cnn (1500 iters, train on the other two sources): hold 70: 0.773 -> 0.920; hold 80: 0.606 -> 0.728.
