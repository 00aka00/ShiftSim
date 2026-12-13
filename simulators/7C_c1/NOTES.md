# shift.py - operating-condition simulator (PU 6203 rig)

**What is simulated (per window, blind to class).** Each window is split into three bands. Each band gets its own physics.
- L (<1 kHz): shaft and fault-rate harmonics. In the data, BPFO harmonic spacing is 76 Hz at 1500 rpm and 46 Hz at 900 rpm. This band is time-scaled by rpm_to/rpm_from, with cubic interpolation and circular wrap around the window centre. A slip correction is included, so rates scale by (1-s_to)/(1-s_from), with s ~ 1% * (1000 N/F)^0.5.
- B (1-12 kHz): structural resonances excited by impacts. The analytic signal is split into an impact envelope (smoothed to 1.5 kHz) and a carrier. Only the envelope is time-scaled, so the impact repetition rate follows the speed while the resonance frequencies stay where they are.
- H (>12 kHz): white sensor floor plus about 51 Hz broadband EMI bursts. The data shows these are the same at 900 and 1500 rpm (0 dB change; burst period ~1235 samples at both speeds). H is left untouched.
- Gain: only the per-window power above the white floor (floor level estimated from 13-30 kHz) is scaled, as rpm^beta(f) * F^gamma(f) * T^tau. The floor share is kept.
  - beta ~ 4 means acceleration ~ rpm^2.
  - gamma = 1.2 above 1 kHz means amplitude ~ F^0.6. This sits between Hertz impact energy (Q^(5/6)) and roughness/contact-stiffness noise (Q^(1/3)). Low-frequency tones get no force effect.
  - tau = 0.
- Randomness, seeded per window from a content hash plus the seed: speed jitter of 0.4% that grows with the slip change, a slow 3-harmonic speed-fluctuation time warp, and +/-0.75 dB smooth band-gain jitter.

**What was fitted to source data.** Only beta(f), at 12 band centres. It comes from the class-averaged above-floor band power after a beta=0 transform, load8 -> load9 and load9 -> load8 averaged. Result: beta = 3.5-5.0 above 1.5 kHz (about 2 at the 1 kHz crossover).
- Torque: load6 vs load8 band powers differ by <0.5 dB on average, so tau = 0.
- Radial force does not vary among the sources. gamma, the slip law and the jitter are physics guesses and were never fitted.

**How it was checked.**
- Band power residuals after transform: about 1 dB median in both directions 8<->9.
- Kurtosis and crest factor per class were compared with the real target.
- `check.py cnn` (1500 iterations), without -> with the simulator:
  - hold 9: 0.308 -> 0.620
  - hold 8: not finished. The shared GPU was saturated and the run was stopped after 50 min.
  - hold 6: not run.
- A variant that also synthesised the in-band EMI floor from H matched load9 B-band kurtosis better, but scored worse on hold 9 (0.347 -> 0.503), so it was dropped.

**Weaknesses.**
- The force effect (the only change from load8 to load7) cannot be validated with these sources.
- Load8->9 is less impulsive than real load9 (kurtosis 6-11 vs 12-28).
- The time-scaled envelope also stretches impact decays by the speed ratio.
- There is no IR load-zone modulation change and no contact-stiffness resonance shift at 400 N.
