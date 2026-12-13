# Condition-shift simulator: notes
Model: x = DC + mechanical part + additive floor (sensor noise and ~50 Hz EMI bursts). In the sources the floor is white
and keeps the same absolute level at 900/1500 rpm and 0.1/0.7 Nm, so it is left unchanged and only the mechanical part changes.
Split: STFT Wiener filter; the floor level per frame comes from 16-30 kHz of the same window (no mechanical content there),
and the removed floor is refilled with white noise of that level.
Speed (r = rpm ratio): impacts and modulation move with the shaft angle, resonances do not.
 - below 450 Hz: kinematic band, baseband resampled in time by r;
 - mode bands (edges in the spectral valleys, modes ~0.65/1.35/3.4/5.9/7.85/9.9 kHz): the carrier (ringing) stays and only
   the band envelope is resampled by r; for r > 1 the short record is spliced on itself at the best envelope lag.
 - mechanical amplitude ~ rpm^p with p per band.
Torque: 0.1 -> 0.7 Nm hardly changes the spectra (mostly < 1 dB), so only a small random transmission change.
Force (no force change exists in the sources, so this is a physics prior with randomisation, scaled by |ln(F2/F1)|):
 - mechanical amplitude ~ F^a, a ~ U(-0.2, 0.8) (contact force drops; the negative end is rattle at low preload);
 - smooth random transmission change per mode region (sd 4 dB per unit ln F);
 - Hertz stiffness K ~ F^(1/3), so f ~ F^(1/6) with mode participation U(0, 0.2): small downward mode shift above 1 kHz;
 - envelope exponent change (load zone / preload alters the impact-to-background contrast) at constant rms.
Randomness is seeded per window from (seed, CRC of the window), so windows are independent; same condition = small-noise identity.
Fitted to source data, all classes together, read off by eye: SPEED_EXP, band edges/centres, and the near-zero torque effect.
The force parameters are not fitted and could not be checked: no source domain differs in force.
Design iterations on the 900 <-> 1500 rpm change (PSD/rms/kurtosis overlays) and on hold 9 used those same sources, so hold-9
numbers are somewhat optimistic for the speed part and say little about the force part.
CNN checks (without -> with): hold 9: 0.319 -> 0.688 (earlier version), then 0.305 -> 0.766 (final, after splitting the low band);
hold 8, final: 0.989 -> 0.936 (1500 it), 0.944 -> 0.990 (3500 it): run noise of ~5 points, no clear effect. All 4 allowed runs are
listed, one seed each; hold 6 was not run.
