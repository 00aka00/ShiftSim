# Simulator of the working-condition change
Model: x = offset + e(t) + v(t). e = sensor noise + inverter bursts/spikes (white to 32 kHz, bursts every ~1200 samples = ~52 Hz).
In the source data the level above 14 kHz and the burst period are nearly the same at 900 and 1500 rpm and at both torques, so e is kept.
v = mechanical vibration below ~14 kHz; split off by a short-frame Wiener gain whose noise level is read above 15 kHz in each frame.
Power of e that leaks into v is put back (random phase) when v is attenuated, so the output power is g^2 (P-N) + N.
v is divided into 9 bands around the rig resonances (0.6, 1.35, 2.1, 3.35, 5.9, 7.8, 9.9, 12 kHz), each demodulated to baseband:
- speed: baseband is time-scaled by rpm2/rpm1 (repetition and modulation rates follow f_r) and remodulated at the SAME mode frequency.
  Amplitude ~ rpm^2 above 0.9 kHz, rpm^0.8 at 0.4-0.9 kHz, rpm^0.3 below. Windows wrap circularly when speed goes up.
  Known flaw: the ring-down also scales with speed (bandwidth x rpm ratio).
- force (no source pair has it, so drawn per window): v ~ F^p, p in [-0.1, 0.7]; impacts above the band's median envelope lose an extra
  F^q, q in [0, 0.5]; modes detuned by F^(0..0.08) (full Hertz contact mode would be 1/6); gain spread per band 0.30|ln F ratio|.
- torque: measured effect is small (median < 0.5 dB, LF of two pittings up to 5 dB): per-band jitter only.
All draws are seeded by seed + the window's own samples, so the result is batch independent and deterministic.
Fitted to sources: speed exponents and jitter sizes only, from class-wise band powers (noise floor removed): 8.8 dB for 900->1500 rpm.
The force constants are physical priors, NOT fitted or verified: there is no force change in the sources.
Checks: 8->9 and 9->8 copies vs real windows (band levels, rms, kurtosis, crest, plots): rms within about 16 % for every class (sampled 200 windows),
the kurtosis rise at 900 rpm (spikes over weaker vibration) is reproduced in part; single strong impacts (class 10) are underestimated at 9->8.
CNN leave-one-domain-out (1500 iterations, one run each, default seed): load9 held out 0.322 -> 0.713; load8 held out 0.988 -> 0.989.
Caveat: the speed exponents were fitted on loads 8 and 9 themselves, so the load9 figure is optimistic; it does not test the force law.
