# Speed-change simulator (shift.py)
Physics simulated (r = target shaft speed / source shaft speed, from rpm; 0.99 x set_hz if rpm missing):
1. Order-domain time warp: the window is resampled by r (polyphase), so every speed-locked event - shaft
   harmonics, BPFO/BPFI/BSF impact trains, f_r and cage-rate modulation - scales with speed. For r > 1 the
   missing tail is continued by WSOLA-style splicing of the window's own best-matching segment (cross-faded).
2. Fixed structural resonances: above ~1 kHz the spectral envelope of the warped window (Gaussian smoothing,
   120 Hz) is re-equalised to the source window's own envelope, so resonance frequencies/shapes stay put
   while fault lines and modulation sidebands keep the new spacing. Bins above the warped Nyquist are refilled
   with the source spectrum.
3. Low band (< ~450 Hz, crossfade to 675 Hz): shaft-rate lines move across a fixed rig transmissibility
   (34-knot dB table, broad mode ~200-260 Hz) and grow as speed^8.
4. Resonance band: stationary background grows as speed^4.5, fault impacts (envelope > 1.5-3 x median
   envelope, soft mask) only as speed^1.5 - so impulsiveness (kurtosis) falls at higher speed, as observed.
Deterministic (seed unused); each window processed independently.
Fitted to the source data (65/70/75 Hz): the transmissibility table + low-band exponent were fitted by
regularised least squares to the 1x..9x shaft-harmonic levels of classes 0-7 across the 3 speeds (the 2x/3x
lines gain 10-20 dB between 65 and 75 Hz, far more than 1x); the band exponents (4.5 background, 1.5 impacts)
come from per-band log-energy vs log-speed slopes (healthy/outer/ball high band ~ speed^4-5, inner-race
impacts ~ speed^1) and a small scan of time-domain statistics.
Checks: synthetic impulse train (shaft line 64->80 Hz, envelope line 232->280 Hz, 3 kHz resonance kept);
leave-one-domain-out proxies (logistic regression on log-band spectra + envelope spectra + amplitude
histograms; per-class kurtosis / crest / low-band fraction of simulated vs real held-out windows); and
`check.py cnn --hold 75` runs (results below). CNN runs are noisy (+-10 % for the same configuration).
CNN (1500 it): hold 75: 0.797 -> 0.822 (final); hold 65: 0.672 -> 0.790 (final). An early version (no
transmissibility table, no impact/background split) gave hold 75 0.794 -> 0.692 in one run and 0.814 in a re-run.
