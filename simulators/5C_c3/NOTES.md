# shift.py - condition-change simulator (PU bearing 6203)
**Model.** x = DC + fault-impact events + background, background = h * e. h is the transmission path: the
minimum-phase smoothed spectral envelope of each window, with a cepstral lifter shorter than half a BPFI period.
- **Speed (r = rpm_from/rpm_to).**
  - Impact events (high-band envelope > 3x median, plus ringing, pieces of at most 192 samples) are copied verbatim, so
    resonance frequency and decay are fixed. Each is moved as a unit to time t*r, which scales BPFO/BPFI spacing, the f_r
    modulation of IR faults, cage/BSF modulation and slip by 1/speed.
  - The background is whitened by h, Fourier-stretched by r (/sqrt(r) keeps the PSD), its emptied top band is refilled
    with noise, and it is recoloured by the same h. Shaft-locked tones and weak dense impacts follow the speed;
    resonances do not.
  - Output: a 3200-sample crop at a random offset. Impact vs background scales as (rpm_to/rpm_from)^alpha, with alpha drawn
    per window in U[0, 0.6] (Hertz impact ~ v^1.2 vs rolling noise ~ v^0.6..1.2: uncertain, so randomised). Level ~ speed.
- **Radial force.** A smooth transmission gain of F_DB(f) dB per unit ln(F_to/F_from), 13 knots from 250 Hz to 26 kHz.
- **Torque.** Ignored: load6 vs load8 differ by less than 0.5 dB in every band.
- Event holes get coloured noise; edge spikes from circular whitening are cross-faded. RNG is seeded by seed + a window hash.

**Fitted.** Only F_DB: the class-averaged band-shape ratio load8/load7, refined once on the 8<->7 and 6<->7 residuals
(band error fell from 1.5 to 1.2 dB). A force exponent for impact energy had no consistent sign across classes, so it is 0.

**Checks.**
- Identity returns the input exactly.
- Synthetic impact trains at 1500 -> 900 rpm: the envelope peak moves BPFI 124 -> 73 Hz (expected 74.4) and BPFO 76 -> 48 Hz
  (expected 45.75, resolution 20 Hz). The band shares of real windows are kept within about 0.03, and a 1500 -> 900 -> 1500
  round trip restores them.
- `check.py` passes. `cnn` with 1500 iterations tests only force/torque, since no source differs in speed: hold 7 went from
  0.569 to 0.718; hold 8 went from 0.990 to 0.985 (saturated). The speed part has no CNN check (physics and synthetic tests only).
