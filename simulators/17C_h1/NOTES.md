# shift.py: speed-change simulator (HUST ER-16K, any set_hz -> set_hz)

Speed ratio r = rpm_to/rpm_from. Each window is split into three bands with zero-phase, mirror-padded FFT filters (low/high crossover 600-900 Hz, power-complementary):
- **Sub-synchronous (< 30-45 Hz)**: drift that is not locked to the shaft (e.g. the 8 Hz line in combo_severe). Passed through unchanged.
- **Shaft band (45-900 Hz)**: shaft harmonics and fault-rate lines, all of which move with speed. The band is time-compressed by r (every frequency times r), and past the window end it is continued periodically using the source shaft period. Harmonic order m = f/f_r then gets a log-amplitude growth of B(m) per Hz of shaft speed, with B = 0.085, 0.22, 0.03, 0.02 for 1x..4x. On this rig 1x and 2x grow steeply with speed, while 3x/4x pass through a ~200 Hz structural mode and stay roughly flat.
- **High band (> 600-900 Hz)**: a source-filter model fitted per window. LPC (order 32, lag-windowed) estimates the structural resonances 1/A(z), whose frequencies are FIXED. The inverse-filtered residual is the impact excitation plus a floor. The residual is time-compressed: e(t) -> sqrt(r) e(rt). This puts impacts at t_i/r, so BPFO/BPFI/BSF and the f_r/cage modulations scale by r while per-impact energy is kept. The result is then re-filtered through the same 1/A(z). Per-impact amplitude is scaled by r^0.4. The background floor of the residual (robust MAD sigma) is raised by adding white noise, which takes the resonance colouring when re-filtered. The floor target is r^4 relative, capped by the rise in absolute rig background, 0.12*(rpm/3861)^3.5 in high-band rms. When slowing down, the floor is spectrally shrunk instead.
- **Domain randomisation**: seeded per-window jitter (seed = crc32 of the window, the conditions and `seed`) on every exponent and per-order gain. It covers the uncertainty in extrapolating to 80 Hz.

What was fitted to the source data (65/70/75 Hz; class-agnostic medians, no fitted models):
- The shaft-harmonic amplitudes per order versus speed, which give B(m).
- High-band rms versus speed, in healthy/weak-fault classes (floor growth: about r^4, and the absolute background) and in impact-dominated classes (about r^0.5-1 in total, including the sqrt(r) from the higher impact rate).

Checks:
- **Synthetic impulse train** (3 kHz ringing at BPFI): the impulse spacing scales exactly by 1/r and the resonance spectrum is kept to about 1 dB.
- **Near-identity (r = 1.0001)**: the band PSD is unchanged.
- **Real data**: envelope-spectrum peaks of simulated 65->75 and 70->75 match real 75 Hz (BPFI 375 -> 402 Hz, 2x f_r 138 -> 148 Hz, combo 496 -> 531 Hz). Band rms, high-band kurtosis and harmonic amplitudes were compared per class against real 75 Hz.
- **`check.py`**: passes.
- **`check.py cnn`** (1500 iterations): hold 75 goes from 0.777 without the simulator to 0.837 with it; hold 70 goes from 0.979 to 0.981. A first hold-75 run, made with an earlier version of the simulator, produced no readable result.

Caveats: B(m) and the noise exponents are partly calibrated on 75 Hz, so the hold-75 result is slightly optimistic. Combo_severe's kurtosis grows with speed in the real data, which this class-agnostic model does not reproduce.
