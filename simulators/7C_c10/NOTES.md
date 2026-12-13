Simulator of a working-condition change (shift.py)

1. Two additive parts. Above ~14 kHz every class has a flat (white) spectrum whose level is the same at 900 and 1500 rpm
   and at 0.1 / 0.7 Nm (within ~0.3 dB; 1 dB for class 11) and which comes in bursts locked to the 50 Hz mains (20 ms).
   This is electrical pickup, not vibration. A time-frequency mask (frame noise level read at 15-30 kHz) splits a window
   into mechanical + electrical; the electrical part and the sensor offset are kept in absolute units (white top-up where
   the mask hides noise). Hence a weaker vibration gives a lower SNR and more visible bursts (kurtosis rises at 900 rpm).
2. Speed: aligned overlap-add time-scaling of the mechanical part changes impact / modulation rates by rpm ratio without
   moving the resonances; amplitude ~ rpm^2 (rpm^0.8 below 900 Hz).
3. Force: mechanical gain F^a, a ~ U(-0.2, 1) (unknown, randomised); contact-controlled modes shift with the Hertzian
   stiffness k ~ F^(1/3), f ~ F^(1/6), participation random and decaying with frequency (source-filter: the smoothed
   spectral envelope is warped); random smooth modal gains (std 3.5 dB per unit |ln F ratio|); impact sharpness exponent.
   No source pair differs in force, so none of these force numbers is fitted.
4. Torque: 0.1 -> 0.7 Nm is small in the sources (mostly < 1 dB), so only a small modal-gain randomisation.
5. Fitted to source data: speed exponents and the mains-locked white-noise model (load8 vs load9 and load6 band powers),
   torque gain std (load6 vs load8). Constants are global, not per class.
6. Not modelled: slip change (<~2 %), DC shift, per-class force response.
Checks: PSD, rms and kurtosis of 9->8 and 8->9 copies vs the real domain (mechanical rms within ~10-20 %).
CNN `--hold 9` (1500 it., not deterministic; 3 runs in total, all listed): first version 0.320 -> 0.707; shipped version
0.303 -> 0.615; first version repeated (same model, different random draws) 0.313 -> 0.610. The first version has a simpler
mask and no noise top-up. The 0.1 spread between repeats exceeds any version difference, so hold 9 did not rank them; the
shipped one was chosen because its PSD noise floor matches load9 better. Expect ~0.6, not 0.71. Hold 6 / 8 were not run
(they barely differ from each other). This tests the SPEED model only; the force change to load7 is untested on real data.
Spectral-feature proxy: real -> simulated load7 0.87 / 0.84 / 0.73 (from 6 / 8 / 9), sim -> sim 0.85: class information
survives the force randomisation (says nothing about realism).
