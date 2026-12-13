# Speed-change simulator (shift.py): notes

**Physics model.** I treat each window as source-filter: speed-locked excitation (impacts at BPFO/BPFI/BSF, AM at f_r or the cage rate, shaft harmonics) passed through a fixed structural path (resonances near 1.9-2.3, 3.3 and 4.5 kHz that do not move with speed). The speed ratio is a = rpm_to/rpm_from (same slip in both, so set-frequency and shaft ratios match), with +-0.3 % random jitter per window.

**What the transform does.**
- It takes a segment of a*N source samples (random start; mirror extension when a > 1, with 256-sample margins and a taper that are cropped off later) and works with the segment's finely sampled DTFT through a frequency map s(f).
- Below 1 kHz (shaft orders and low fault-rate harmonics): s = f/a. This is plain re-timing, so every order moves.
- Above 1 kHz: 1 kHz-wide bands, with the band grid at a random offset in each window. Inside a band, s = c + (f-c)/a, so each band's complex envelope is stretched in time (impact spacing and modulation rates scale) while its carrier c stays put (resonances fixed). This acts like time-scale modification for the resonance band, so ringing frequencies keep their place and only the repetition rate changes.
- Speed gains: amplitude scales as speed^Q, with Q = 6 below about 8 shaft orders, Q = 2 above 16 orders, and a cosine blend in between. The DC offset is left unchanged.

**Fitted to source data (only two exponents).** Log band power against log speed across the 70/75/80 Hz files, median over the 9 classes, gives power slopes of about 12-16 for orders below 10 and about 3-8 for the resonance bands. I checked the low-band fraction (<1 kHz) of simulated against real windows for all six source pairs: Q_LO = 6 brings its mean bias to about 0, while Q_LO = 2 or 4 leaves the low band too strong.

**How I checked it.**
- check.py passes.
- Class-mean log-PSD distance between simulated and real windows of the held-out speed: 75->70 is about the same as raw, 80->70 is better than raw (0.47 vs 0.55).
- Kurtosis and crest factor move toward the target values.
- A first try (plain resampling plus a spectral-envelope equaliser to move resonances back) did worse than raw. Resonances are too sharp for that equaliser, so I replaced it with the band-wise carrier-preserving map.
- CNN leave-one-domain-out runs (check.py cnn, 1500 iterations; accuracy without the simulator -> with it):
  - hold 70 (from 75 and 80, the downward direction like the 65 Hz target): 0.787 -> 0.861 with Q_LO = 6; an earlier run with Q_LO = 4 went 0.783 -> 0.833.
  - hold 80: 0.431 -> 0.649.
  - hold 75 (interpolation, one upward and one downward source): 0.719 -> 0.700, a slight loss. It may be noise or the mirror extension used for upward shifts.
  - That used all 4 allowed runs; I tuned on hold 70 only.
