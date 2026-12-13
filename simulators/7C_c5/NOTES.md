# Simulator notes
Signal model: window = sensor offset + electrical interference (EMI) + noise floor + mechanical vibration.
1. Offset, noise floor and EMI spikes do not depend on the condition (checked: estimated EMI rms agrees between load8 and load9
   within 12 %, mostly < 3 %, for each class; EMI bursts repeat about every 20 ms at both speeds). They are separated by a sparse
   single-sample model fitted on the >14 kHz band, where the structure does not respond, and added back unchanged.
   Thus a weaker vibration automatically gets a lower SNR, a more spiky look and a larger relative offset.
2. Speed: grains of the mechanical part are copied 1:1 (ringing frequencies fixed) while their spacing is scaled by
   rpm_from/rpm_to (impacts run at speed 1, the gaps between them are stretched/compressed). Amplitude ~ rpm^a(f);
   a(f) is the class-median exponent per band fitted on source load8 vs load9 (0.1 near DC ... 2 at resonances),
   with a random smooth spread of 0.35.
3. Torque: 6 vs 8 show nearly no change; only a tiny random band gain (exponent sd 0.04).
4. Force (no source data; physics prior + randomisation): amplitude ~ F^p(f), mean p 0.7 (contact pulses, low f) to
   0.45 (resonances), with a common random part and a smooth band-dependent random part (sd 0.35 each, so p may be
   < 0 or > 1); contact-stiffness modes move ~ F^q, q in 0..1/6, fully below 2 kHz and 20 % of it above 4 kHz;
   impact/background contrast changes randomly (load zone). Applied as a zero-phase Wiener-type filter on the
   mechanical power above the noise floor only.
Randomness: one generator per window (seed + window content). All random terms vanish when a quantity does not change.
Force is the unverifiable part: no pair of sources differs in force.
Checks (1500-iteration CNN): hold load9 0.359 -> 0.642 (optimistic: speed exponents were fitted on 8 vs 9, though not
per class; run before two small force-model edits, which do not act there). Blind test of the force-style randomisation: training on 6+8 plus
their "400 N" copies and testing on load9 (a spectral/level change it was not fitted to) gives 0.568; widening the
exponent spread 0.35 -> 0.60 gives 0.431, hence 0.35 (chosen on load9). Also compared rms, kurtosis, p2p/rms per class
for 8->9 and 9->8 against the real data (9->8 copies of EMI-heavy classes stay a bit too spiky).
Hold load8 (near-trivial because load6 is almost identical): 0.982 -> 0.928, so the 9->8 copies cost some accuracy.
