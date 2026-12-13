# Condition-change simulator (7C_c9)
Window = single-sample electrical spikes (inverter/EDM, white, up to 32 kHz) + mechanical vibration (< 13 kHz) + sensor floor.
1. Spikes and floor do not depend on the condition (spike peaks and the >16 kHz PSD are equal in load6/8/9): the spikes are
   split off by a CLEAN loop on the >14 kHz band, carried over unchanged (circularly re-timed when the speed changes);
   the floor removed by attenuation is put back as Gaussian noise; boosts act only on the Wiener mechanical share.
2. Speed: all repetition rates scale by rpm_to/rpm_from by transient-aware WSOLA: grains at original speed at impacts,
   quiet gaps shortened/lengthened, so resonances and impact shapes do not move. Slower->faster needs more than one
   window: it is looped at the lag where its impact envelope repeats.
3. Speed amplitude law: rpm^p(f), p = 0.3 / 1.1 / 1.75 at 0 / 700 / >=1500 Hz (fitted by hand to load8 vs load9 PSDs).
   Slower -> clearer impacts over background (envelope exponent).
4. Force: amplitude ~ F^b, b ~ U(-0.1, 0.8) per window; contact-stiffness modes (Hertz, f ~ F^(1/6)) move by a random
   smooth share 0-0.5(+-0.2) of the Hertz shift, by warping the window's own smoothed spectral envelope; load-zone
   modulation at f_r (depth <= 0.25) and random impact/background contrast (envelope exponent sd 0.18).
5. Torque: no systematic change found (load6 vs load8), only +-1 dB band-gain spread. Transfer-path uncertainty is a smooth
   random band gain (700 Hz correlation) plus tilt: 3.2 dB (1000->400 N), 2.4 dB (1500<->900 rpm), 1 dB (torque).
Force effects could NOT be fitted: no source pair differs in force. Those ranges are physics priors, deliberately
randomised per window so the CNN sees a family of plausible low-load responses (domain randomisation).
Checks: per-class rms, kurtosis, peak/rms, PSDs and waveforms of 8->9, 9->8, 6->8 against real windows (100 per class;
8->9: rms within ~7 %, kurtosis close for most classes). 9->8 is weaker: valleys between resonances are filled in the
spiky classes, class 1's 3.5 kHz mode is under-excited, some kurtosis is too high.
Leave-one-domain-out CNN (1500 it., one seed, 3 runs in total): hold 9 0.316 -> 0.694 with 1.2 dB speed spread, 0.305 -> 0.731
with 2.4 dB (kept; so the held-out load9 selected this value; baseline itself varies by ~0.01); hold 8 0.978 -> 0.980 (run
with 1.2 dB). The force spread was then raised from 2.5 to 3.2 dB by analogy; that choice was not tested.
