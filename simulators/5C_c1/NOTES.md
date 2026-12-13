# shift.py: working-condition simulator for PU 6203 vibration windows

**Physics simulated.** Each window is split into DC, a low band (< ~400 Hz) and a high band. On a speed change r = rpm_to/rpm_from:
- **Impacts.** Clusters of samples above 4.5 robust sigma are detected in the high band. Each impact grain (onset to envelope decay) is kept intact, so the fixed resonance frequencies and decay times do not change. The grains are placed again at times stretched by 1/r, so BPFO/BPFI/FTF rates and the f_r modulation of IR impacts all scale with speed. For speed-ups the window is periodically extended to supply the extra impacts.
- **Background.** Rolling/structure noise between impacts is rebuilt for the new duration from random power-complementary grains, which preserves its spectrum.
- **Low band.** Time-resampled by r, so shaft harmonics move with speed.
- **Amplitudes.** Mechanical amplitudes scale as r^b: background b ~ U(0.8, 1.5), impacts b_bg + U(-0.2, 0.4) (Hertz impact ~ v^1.2), low band b ~ U(1, 2).
- **Tilt.** A first-order spectral tilt with corner fc*r (fc ~ U(4, 10) kHz) models the longer defect over-roll / roughness pulse at low speed.
- **Slip.** Slip is modelled as 1.5 % jitter on r, plus 1 % jitter on impact spacing.
- **Noise floor.** The flat floor above the ~11.5 kHz roll-off of the measurement chain is treated as electronic. It is estimated per window from 13-30 kHz, and the mechanical scaling is applied only to the power above it (spectral gain sqrt((g^2 (P-N) + N)/P)). As a result, SNR drops at low speed.

**Fitted to source data.**
- **Floor.** The per-class floor is identical across load6/7/8 (within 0.5 dB), which supports keeping it fixed.
- **Radial force.** A 12-value band curve (dB per 1 kHz band, 0-11 kHz) is fitted as the median over classes of mechanical power for load7/load8 (400 vs 1000 N). It is applied in proportion to log(F_to/F_from), and impacts and background get the same gain. Overall, 400 N gives about -1.2 dB.
- **Torque.** Torque (load6 vs load8) changed bands by < 0.6 dB, so it is ignored.
- **Not fitted.** Nothing about speed could be fitted, because all sources run at 1500 rpm. The speed exponents and tilt are physics priors, randomised per window.

**Checks.**
- Envelope autocorrelation of simulated 900 rpm windows moves the OR period from 836 to ~1389 samples (expected 1393). IR period 527 maps to ~880-930.
- Near-identity speed (1490 rpm) preserves kurtosis and rms.
- check.py validates (deterministic per window: the seed is derived from the window content).
- LODO `check.py cnn --hold 7` (1500 it): 0.5745 without -> 0.7125 with simulator. Note this is in-sample for the force curve. Holds 6 and 8 were not run, because the shared GPU was saturated.

**Weaknesses.**
- The speed amplitude laws and the tilt are not validated on any data.
- Sub-threshold BPFO periodicity in the noise-like classes is lost, because their background is re-synthesised.
- The floor/mechanical split assumes a white electronic floor.
