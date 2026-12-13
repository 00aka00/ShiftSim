# shift.py: physics simulator of a working-condition change

- Each window is split (after removing DC and the end-to-end ramp, so the FFT split leaves no edge artefacts) into a
  shaft-locked low band (< ~600 Hz) and a resonance band (> ~600 Hz).
- Speed (r = rpm_to / rpm_from): low band is resampled in time (its frequencies move with f_r), amplitude x r^2
  (unbalance/centrifugal forces scale with the square of shaft speed).
- Resonance band: WSOLA time-scale modification. Resonance frequencies stay put while the impact repetition rate
  (BPFO/BPFI) and the f_r modulation of inner-race faults scale by r. The time warp is transient-preserving:
  impacts (high smoothed envelope) are copied at rate 1, and the quiet parts between impacts take up the stretch,
  so the ring-down shape is kept. Variety comes from a random start offset, seeded by seed + a hash of the window.
- Impact amplitude x r (impact velocity), plus a mild excitation roll-off r^(0.4 f/10 kHz), because slower impacts last longer and excite high resonances less.
- The sensor noise floor (white, 1.1e-7 /Hz) does not scale with speed. It is topped back up after scaling, so the
  SNR falls at low speed.
- Radial force: a smooth transmission gain vs frequency (19 dB values) is applied to the resonance band, scaled by
  log(F_to/F_from)/log(400/1000). Torque is ignored: the 0.1 vs 0.7 Nm domains differ by < 1 dB per band.
- What I fitted to source data: (a) the 19-band force curve = mean over the 12 classes of the dB ratio of band PSDs,
  load7/load8. (b) The noise floor = the lowest flat PSD level at 14-32 kHz across classes. Everything else
  (exponents 2 / 1 / 0.4, 600 Hz split, WSOLA sizes) is a physics guess. Load9 data was never seen.
- Checks: envelope spectra of transformed load8 -> 900 rpm. Outer-race peak 76 -> 46 Hz (expected 45.75), inner-race
  BPFI-f_r sideband ~100 -> ~60 Hz (expected 59). The log-PSD shape above 2 kHz is kept (corr 0.97-0.996), so the
  resonances do not move. Same-condition transform is the identity. check.py passes.
- CNN leave-one-domain-out (only force/torque changes exist among the sources, so speed cannot be checked this way):
  hold load7: 0.653 -> 0.721 with the simulator. This is optimistic because the force curve was fitted with load7.
  hold load8: 0.997 -> 0.990, already at the ceiling (load6 is almost the same as load8).
  The 1500 -> 900 rpm part, the one that matters for load9, is checked only by the envelope/PSD checks above.
