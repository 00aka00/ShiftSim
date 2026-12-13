# shift.py: notes on the physics simulator

**Signal model.** x = dc + m + e. Three things are condition independent: the DC offset, and an acquisition artefact *e*. The artefact is a set of bursts that each sit on one sample parity (every other sample). Its spectrum is flat from 0 to 32 kHz, its level is fixed per bearing session, and it is equal on load6/8/9. Above 12 kHz it is impulsive (kurtosis 7-40), so it is not Gaussian noise. Because e[n](-1)^n = +-e[n] inside a burst, its spectrum mirrors about 16 kHz. *e* is therefore rebuilt from the >16 kHz band, where there is no mechanics: 2*h on the parity whose residual is cleaner above 12 kHz. That takes 12-20 dB off the 12-16 kHz residual. *e* is kept unchanged, and only the mechanical part *m* (<16 kHz) is transformed.

**Physics applied to m:**
1. Impact repetition rate scales with rpm*(1-slip). Slip is 1 % at 1000 N and grows as sqrt(1000/F). *m* is band-limited-resampled in time, so impact spacing and shaft lines follow the speed. Above about 1 kHz, the source window's own smoothed spectral envelope (300 Hz) is re-imposed, because structural resonances do not move with speed. Impact power is set proportional to impact rate.
2. Impact amplitude above 1.5 kHz scales as rpm^1.4 * F^a, with a ~ U(0.6, 1.2) drawn per window (ball load on the defect, Hertz contact). Below 0.7 kHz (rig and rotor band) the amplitude is nearly condition independent: F^U(0, 0.4). There is ±1.5 dB of per-window jitter.
3. Torque has no direct effect: load6 and load8 differ by less than 0.3 dB in every band once e is removed.

Because *e* stays fixed, a weaker *m* (lower force or speed) lowers the mechanics-to-artefact ratio and makes the window more impulsive. Real load9 shows this: kurtosis of class 2 goes from 5 to 20 at 900 rpm, while its mechanical part alone stays Gaussian. Randomness is seeded by (seed, crc32 of the window), so each output depends only on its own window.

**Fitted to source data.** Only A_SPEED = 1.4 was fitted. It is the median over classes of the per-band load9/load8 power ratio of *m* (1.5-12 kHz), with the impact-rate factor removed. The other constants were read off the spectra (the 16 kHz mirror, the band edges) or come from physics (force law, slip).

**Checks.**
- Band-power and kurtosis tables of simulated vs real windows for load8->9 and load6->8.
- A logistic-regression proxy on log band powers.
- Proxy result, load8->9: median log-kurtosis per class is now close to the real load9 values (before, classes 2/4/7/8 were under by about 1). The band-power gap dropped from 0.75 to 0.65 (natural log), and the proxy classifier rose from 0.34 to 0.52.
- `check.py cnn --hold 9` (1500 iterations): 0.322 without the simulator, 0.529 with it.
- For load7, the windows simulated from load6, load8 and load9 agree on per-class kurtosis, so the three sources give a consistent picture of the target.
- The force law itself cannot be checked against data, since no source pair differs only in force. That is why its exponent is randomised.
