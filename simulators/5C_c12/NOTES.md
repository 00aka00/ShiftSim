# Simulator notes (load6/7/8 -> any condition, aimed at load9 = 900 rpm)
1. Split. All classes have a flat spectrum above ~13.5 kHz whose time pattern (bursts ~19 ms apart, clicks every ~1.45 ms)
   is the same for IR and OR bearings, does not match the shaft/BPFO/BPFI periods, and whose absolute level is the same in
   load6/7/8. I treat it as electrical/sensor noise. HF local power gives the noise floor; Wiener-type spectral subtraction
   (STFT, 2 ms) gives the vibration estimate v.
2. Repetition/modulation. Impact onsets are detected per window; a transient-preserving WSOLA time-scale change spaces
   them by rpm1/rpm2 while ring-down and resonance frequencies keep their own time scale. Random start (a 900 rpm window
   uses 30 ms of source) and 0.5 % speed/slip jitter.
3. Amplitude. v ~ (rpm2/rpm1)^p, p in U(0.6, 1.5); contact-pulse low-pass corner proportional to speed (extra loss at HF);
   force gain per frequency; smooth random per-mode gain (sd 0.2 neper at full change) because modal participation varies.
4. Force. Modes near 3.3 and 5.8 kHz move with contact stiffness (single-sideband shift, f0 ~ F^0.09 / F^0.035, +-30 %).
5. Noise. Electrical noise keeps absolute level and timing, so SNR drops at low speed. Below 13.5 kHz it is re-synthesised
   as white noise with the HF envelope. DC offset is kept.
Fitted to source: force exponents per band and mode shifts (load7 vs load8), noise cut-off. These constants used load7 AND
   load8 data, so the hold-7 / hold-8 checks are optimistic (not fully independent leave-one-out tests).
Assumed, NOT fitted: everything about speed (p range, pulse corner, EMI independent of rpm); all sources are 1500 rpm.
Checks: envelope autocorrelation of outputs at 900 rpm: OR 1392/1396 samples (expected 1399), IR 883-900 (expected 862,
   source itself 529-531 vs 517); spectra and time plots by eye. At 2200 rpm OR is right, IR is limited by the minimum
   event gap. The speed change itself cannot be validated with the data available.
CNN (1500 it): hold load7 0.6131 -> 0.7449 with simulator; hold load8 0.9893 -> 0.9871.
