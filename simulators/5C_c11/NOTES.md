# Simulator notes (load6/7/8 -> load9 and any other condition pair)

Model: x(t) = h(t; force) * e(shaft angle) + n(t), applied blindly to each window (no class knowledge).
1. Source-filter split: minimum-phase filter from the smoothed (70 Hz) periodogram = structure h; whitened residual = excitation e.
2. Speed: e is a function of shaft angle, so its time axis is dilated by rpm_from/rpm_to (+-1 % slip/tolerance): impact spacing,
   shaft modulation and pulse length scale with speed. A random stretch of the window is kept. h stays fixed in Hz and is
   re-applied causally, so ring-down times do not stretch. The band emptied by the dilation is refilled by spectral replication.
3. Amplitude: structure-borne level ~ speed^q, q ~ U(0.5, 1.7); slower contact pulses give a random HF tilt; impact/background
   balance is randomised. These, and the 2.5 dB random transmission gains, are PRIORS: no speed change exists in the sources.
4. The <1 kHz humps (OR/IR pitting) may be pulse shape (scales with speed) or a mode (fixed): blended at random per window.
5. Force: contact stiffening. Resonance stretch (about +4.5 % at 3.3 kHz, 2.2 % at 5.9 kHz, 400 -> 1000 N) and level change
   at knots, log-interpolated in force. Torque: no transformation.
6. Interference: spiky white noise with ~18.9 ms bursts fills 13-32 kHz. Its level and period were unchanged over load6/7/8, so
   it is treated as electrical and kept at ABSOLUTE level while vibration shrinks (SNR falls with speed). Its rate under a speed
   change is unknown: 65 % unchanged, 35 % shaft-locked.

Fitted to source data: the force warp/gain tables (class-averaged load7 vs load8 spectra), hand-rounded; the 13 kHz band edge.
Checks: with all randomness off, simulated 900 rpm band levels match the source (amplitude law off) within about 1 dB, except
7.8 kHz (-1 to -2 dB, narrow line, measured before the 70 Hz change); envelope lines move to ~47/94/137 Hz for OR faults
(expected 45.75 x n; clear for OR_EDM_L1 and OR_pitting; other classes mix in the 53 Hz interference). Impact kurtosis is under-reproduced for IR_EDM_L1 and IR_pitting_L2; the randomised balance partly repairs it.
The force tables were fitted on load7 vs load8, so the hold-7 and hold-8 scores below are optimistic, not a clean held-out test,
and they test only the force part. The speed part could not be validated.
cnn --hold 7: 0.593 -> 0.804 (100 Hz smoothing), 0.586 -> 0.812 (70 Hz, final equal-speed path; only the speed branch was edited later).
cnn --hold 8: 0.975 -> 0.993 (100 Hz version). The first two runs overlapped for a short time (auto-backgrounded command).
