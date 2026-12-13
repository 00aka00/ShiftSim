# Simulator of a working-condition change (PU bearing vibration)
Model: x = DC offset + mechanical vibration + inverter EMI spikes + white sensor noise.
1. EMI spikes (1-2 samples, PWM-spaced, bursts every ~19 ms, locked to the shaft/electrical angle, present in all
   classes) are separated by a sparse deconvolution of the band >14 kHz (no mechanical energy there). Their height
   and pulse spacing stay; the bursts are re-timed with the speed ratio s = rpm_from / rpm_to.
2. Sensor white-noise floor (estimated above 14 kHz per window) and DC offset stay; so SNR falls when the speed falls.
3. Mechanical part: time-stretched by s with a transient-preserving WSOLA: impacts are replayed at original speed
   (same resonances and decay), the gaps absorb the stretch, so BPFO/BPFI spacing and f_r modulation scale with rpm.
   In 35 % of the windows the part below a random 350-900 Hz is instead resampled (spall entry/exit kinematics).
4. Amplitude ~ (rpm ratio)^a, a = U(0.8,1.6) (prior, impact velocity), with a tilt: high resonances lose more at low
   speed (softer, longer excitation). Not identifiable from the sources (all 1500 rpm), hence randomised per window.
5. Force: contact modes (2.5-7.2 kHz) shift ~115 Hz per ln(force), band gains ~ force^e; both fitted on load7 vs load8.
   Torque: load6 vs load8 show almost no change, so only a tiny jitter. Smooth random band gains (ln sd 0.2 per
   ln force, as measured across classes between load7 and load8; 0.35 per ln rpm, prior) express transmission scatter.
Randomness is seeded from the window's own bytes + seed (deterministic, window-independent).
Checked on sources 8 -> 900 rpm: impact period (envelope autocorrelation) 13.1 -> 21.8 ms for outer-race classes
   (theory 21.8), EMI burst period 18.6 -> 31.4 ms, resonance peaks unchanged, noise floor >14 kHz unchanged;
   identity condition returns ~ the input (corr 0.99); any rpm ratio tested (0.2x to 4x) gives finite output.
CNN leave-one-out (1500 it.): hold load7 without 0.5167 with 0.6422 (optimistic: force constants were fitted on
   load7 vs load8, i.e. including the held-out domain); hold load8 without simulator 0.9973   with simulator 0.9444   (1500 iterations).
   No source pair differs in rpm, so the speed part is not validated by any classifier check.
