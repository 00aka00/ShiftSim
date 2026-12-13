# Simulator notes
1. Split (time-frequency Wiener mask): the >16 kHz band carries no bearing resonance in any class; it is broadband bursts
   every ~19.1 ms (converter EMI), same in all classes and unchanged by force. The flat EMI density is subtracted from
   0-14 kHz, giving window = DC offset + EMI/noise floor + mechanical part. DC is kept; EMI keeps its absolute level (so
   SNR drops when the machine slows).
2. Speed change (r = rpm_to / rpm_from): the mechanical part is time-stretched by 1/r (+-1.5 % slip/speed jitter, random crop)
   with WSOLA. Detected impact responses (envelope > 2.2x median) are copied rigidly at rate 1 (resonances and
   ring-down do not move with speed); gaps get the stretching, built only from grains of the same gap. Impact and f_r
   modulation intervals thus scale with 1/r; carrier frequencies stay. Windows without clear events are stretched uniformly.
3. Amplitude: mechanical gain r^p(f), p ~ U(0.6,1.6) at 3 kHz (impact momentum ~ v) plus tilt U(-0.1,0.3) per octave (longer
   kinematic impact, less HF). In half of the windows the <950 Hz roll-over pulse is slowed by a random part of r.
   EMI pattern is kept or stretched (50/50), +-1 dB.
4. Force change: resonance gain curve (dB per decade of force, 13 knots) and a small detuning of the
   contact-controlled 2.6-7 kHz modes (f ~ F^0.035). Torque: no effect (load6 and load8 spectra agree within ~1 dB).
5. Randomisation: smooth per-band gain jitter (sd 2 dB for speed, 1.2 dB for force, 0.5 dB otherwise) covers the unknown
   transmission; the RNG is seeded by (seed, CRC of the window), so a window's output does not depend on the others.

Fitted to source data: force gain curve and detuning (class-mean load7 vs load8 spectra, rounded and shrunk, class-independent).
Speed exponents are priors from physics: all sources run at 1500 rpm, so speed behaviour could NOT be fitted or validated.

Checks: check.py; waveform/spectrogram plots before and after; rms, kurtosis, crest per class (OR EDM: 4 impacts per window ->
2-3, as 21.9 ms spacing at 900 rpm requires); rms 0.5-0.65x. CNN leave-one-domain-out (1500 iterations), one run each:
hold 7: 0.6401 without -> 0.7070 with simulator (optimistic: load7 was used in fitting the force curve).
hold 8: 0.9948 without -> 0.9915 with simulator. Envelope-spectrum check 1500->900 rpm (load8, OR classes): BPFO line 76 Hz -> 44-48 Hz
(expected 45.8 Hz).
