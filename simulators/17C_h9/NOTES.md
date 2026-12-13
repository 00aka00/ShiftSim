# shift.py: speed-change simulator (HUSTbearing, set frequency A -> B)
- Speed ratio r = rpm_to / rpm_from. Each window is split in the frequency domain into three parts:
  (1) drift/DC below about 20 Hz: kept as is (not shaft-locked);
  (2) the shaft-harmonic band, 30 to about 750 Hz: the analytic signal is compressed in time by r, so k*f_r and its sidebands move to k*r*f_r;
  (3) the resonance/impact region above about 750 Hz: non-overlapping 800 Hz sub-bands. Each band is read at the compressed time
      (it is demodulated before interpolation, so this is exact) and then shifted back by -fc*(r-1). The structural resonances
      (carriers) therefore stay put, while the impact repetition rates (BPFI/BPFO/BSF = 5.43/3.57/2.32 f_r) and the f_r / cage AM
      speed up by r. The shift is referenced to the window centre, so at r = 1 the output equals the input and the band carriers stay coherent.
- The time map reads source time r*t + offset modulo P, where P is a whole number of source shaft revolutions. A 160-sample
  cross-fade at the wrap point avoids a fake impact click. The offset and a 0.4 % jitter of r (slip) are random, seeded per
  window from its content and the seed. Energy is preserved (output/input RMS 0.97-1.0 for r between 0.77 and 1.23).
- Amplitude laws are coded in (gain r^P per band, plus a median-envelope split of each sub-band into background and impact excess)
  but switched off (P = 0). Fitted on the source data (band RMS vs log speed, 65/70/75 Hz): shaft band P about 8 (2x harmonic
  near a resonance at about 150 Hz); broadband P about 4 for healthy/outer/ball and 0-1 for inner/combo; combo_severe is
  dominated by speed-independent low-frequency bumps.
- How I checked it: per-class band spectra and kurtosis; a feature + logistic-regression proxy; a CPU copy of the benchmark CNN
  (400 iterations, trained on simulated data only, tested on real 75 Hz); unit tests (noise, sinusoids, decaying 3 kHz burst train
  -> spacing / r, carrier unchanged); check.py cnn (4 runs; the "without" baseline itself varies 0.71-0.79 between runs):
  * v1, amplitude laws on (P_LO 5 + fitted H(f), P_BG 4, P_IMP 1), --hold 75: 0.7906 without -> 0.7417 with the simulator (worse).
    In the CPU proxy every gain variant scored below no-transform (0.64-0.81 vs 0.856).
  * Kinematics only, earlier version with an interpolation bug (lost high-band energy, scrambled band phases):
    --hold 75 0.7675 -> 0.7975; --hold 65 0.6867 -> 0.7311.
  * Final (kinematics only, bug fixed): --hold 75 0.7133 -> 0.7317.
- Caveat: at 75 Hz the ball faults look almost like healthy (they differ only in an 8-10 kHz band). That is most of the remaining
  error, and these runs cannot tell the gains apart from run-to-run noise.
