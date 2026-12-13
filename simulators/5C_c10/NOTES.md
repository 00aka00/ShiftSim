# shift.py - what is simulated (r = rpm_to/rpm_from)
1. Sensor chain is condition independent: DC offset, white floor and one-sample wide-band EMI spikes keep their absolute
   level. Spikes are found by matching pursuit above 16 kHz; spikes + floor do not shrink, so SNR drops with speed. For
   r < 1, half of the windows have the spike train slowed with the shaft (unknown which is true).
2. Inverter side bands at 7998 Hz +- 10 f_r: fitted, removed, re-inserted at the new f_r, amplitude unchanged.
3. Impact rate and modulation: WSOLA time stretch by 1/r with a variable-rate time map. Detected impacts (attack + ring
   down) are copied at rate 1, only the gaps stretch, so resonances stay put and repetition/modulation rates scale.
   In 35 % of windows the < 900 Hz part is stretched rigidly (forced motion of the ball through the defect).
4. Structure-borne amplitude ~ r^p, p ~ U(0.8,1.8), plus a -0.1..0.3 exponent per octave above 3 kHz; the impact /
   background balance gets a random gain. The gain never removes the sensor floor (the floor is refilled).
5. Force: resonances ~ F^0.03 (plus small random shift), smooth per-band dB law (FORCE_DB, dB per unit ln F). Torque: only jitter.
6. Unknown class-specific transmission changes: random smooth EQ per window, sd grows with |ln ratio| (~2.5 dB for 1500->900).

Fitted to source (load6/7/8, overlapping windows stitched to 1-2 s records): white floor unchanged (+-0.4 dB above 15 kHz)
between loads; EMI spikes identical in all loads; 7748/8248 Hz lines; FORCE_DB = rounded median 8->7 / 6->7 band change;
KAPPA from PSD shift 8->7 (0.96 at 3 kHz, 0.98 at 6 kHz, 1.00 above); EQ sd from the class scatter of those changes
(1.3-3 dB). load6 vs load8 is almost identical (torque has little effect). Speed-law constants (P, Q, SD_SPEED, P_LOW)
are physical priors: no source pair differs in speed, so they are NOT validated.

Checks: waveforms, PSD and envelope spectra in orders against source (BPFO 3.05 order peak preserved); odd condition pairs finite.
`cnn --hold 7`, 1500 it: 0.583 -> 0.781, but FORCE_DB/KAPPA were fitted using load7, so this is in-sample (optimistic).
Same with FORCE_DB = 0, KAPPA = 0, SD_FORCE 3.5 (no load7 trend): 0.531 -> 0.616. The no-simulator baseline itself moves
by ~0.05 between runs. `cnn --hold 8`: 0.995 -> 0.992 (no harm). 3 cnn runs in total.
