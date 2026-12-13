Physics simulated (`shift.py`)
1. Split: x = DC + mechanical + electrical interference. Above 13.5 kHz the sources hold only flat, bursty noise: same level
   per class in all three loads, burst spacing 1186/1267 samples in every class. It sets a 2 ms-frame Wiener mask; the
   interference keeps its time and level. That it ignores speed is an ASSUMPTION (all sources are 1500 rpm); the spacing
   is not an integer multiple or fraction of the shaft period.
2. Speed: transient-preserving WSOLA stretches the mechanical part by rpm_from/rpm_to. Impacts and ring-downs are copied
   at natural rate, only gaps stretch, so resonances stay put and rates move. Below 300 Hz: plain resampling.
3. Amplitude: mechanical gain (rpm ratio)^alpha, alpha ~ U(0.7, 1.7) per window, steeper at high frequency (softer
   contact pulses) and for impacts. Alpha, tilt and impact exponents are PRIORS from physics, not fitted.
4. Force: gain curve in dB, scaled by log force ratio. Torque: negligible in the data (load8-load6 mostly < 0.5 dB).
5. Smooth random EQ for path scatter, sd growing with the size of the change (1.5 dB at 1500 -> 900 rpm; hand-set).
Fitted to source data: only the 32-value FORCE_DB (load8 - load7, mean over classes; uses class-block means).

Checks
- Simulated load8 -> 900 rpm envelope peaks: OR 76.2 -> 45-47 Hz with harmonics (expected 45.8). Inner race is weaker:
  class 10 gives no clean 74 Hz peak, class 0 peaks at 58.6 Hz (interference/low window count per rev; not resolved).
- cnn --hold (1500 iters; without / with). Baseline is not repeatable: same seed and data gave 0.522, 0.617, 0.582.
  hold 7, first version: 0.522 / 0.724. hold 7, final: 0.617 / 0.767. Both IN-SAMPLE: FORCE_DB was fitted using load7.
  hold 7, FORCE_DB set to zero (leak-free, via the functions in check.py): 0.582 / 0.657.
  hold 8, final: 0.996 / 0.990 (no gain, slight loss; FORCE_DB also saw load8). hold 6 not run. Single runs throughout.
- The change between the two versions (protecting whole frames around impacts) was made from waveform plots, not scores.
- No source changes speed, so the main step (900 rpm) is checked only by envelope rates, not by any classifier.
