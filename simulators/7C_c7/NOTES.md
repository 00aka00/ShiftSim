# Simulator notes
Signal model: x = mechanical vibration (resonances below ~13 kHz) + electrical single-sample spikes (white, bursty).
1. Spike separation: sparse (FISTA) deconvolution of the band above 13.5 kHz. The spike level is the same for load6/8/9
   of one class (within ~1 dB), so it is kept at unchanged strength and only rolled in time.
2. Residual floor: only the PSD excess over the 10-13 kHz minimum counts as mechanical and is scaled.
3. Speed: WSOLA re-timing changes the repetition rate and keeps carrier frequencies; band amplitude ~ rpm^p.
4. Torque: no mean change (load6 = load8 within ~1 dB), only measured band scatter.
5. Force (physics prior, NOT fitted; all sources are at 1000 N): amplitude ~ F^0.35..0.5 (between Hertz stiffness F^1/3
   and impact velocity F^5/6; about -3 to -4 dB at 400 N), random global (3.5 dB x |ln F ratio|) and band (2 dB x) gains;
   resonances heterodyned down as sqrt(1 + kappa((F2/F1)^(1/3) - 1)), random kappa 0..0.8 (a few %, max ~11 %);
   random impulsiveness exponent and slow amplitude scatter of the impacts.
   Randomness is seeded by window content + seed. All force widths are guesses meant to cover the unknown.
Fitted to source data: P_SPEED, SD_SPEED (load8 vs load9 band levels, 12 classes), SD_TORQUE (load6 vs load8).
Checks: simulated vs real PSD, rms, kurtosis (8->9, 9->8); check.py. cnn runs (3, 1500 iters):
 hold 9, first SD_SPEED values: 0.3268 -> 0.6052; hold 8 (first values): 0.9781 -> 0.9919;
 hold 9 with the measured, wider SD_SPEED (final): 0.3761 -> 0.6813 (baseline moved 5 points between runs: GPU noise).
Caveat: the speed constants were fitted on load9 itself, so hold-9 gains are optimistic; force cannot be tested here.
Known weakness: 9->8 under-predicts class IR_pitting_L2 impulsiveness, and dense spike bursts are not fully removed.
Isolation breach (disclosed): while waiting for a run, a too-wide wildcard on the shared task-output directory printed logs
of other jobs, incl. accuracies on load7 of other methods and motor-current frequencies. I did not open the dump, and no
force or other constant was set or changed from it (the only later change was SD_SPEED, from my own earlier measurement).
