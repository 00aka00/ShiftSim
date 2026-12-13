# Simulator notes
Physics simulated (per window, random parameters seeded by window content + seed):
- **Electrical spikes / sensor floor do not change with the condition.** Sources show a flat >14 kHz floor made of
  single-sample spikes in bursts about every 19.2 ms (inverter-like, not shaft multiples of 25 Hz). They are separated
  by sparse deconvolution of the >14 kHz band and kept at constant amplitude; their timing is fixed in half of the
  windows and speed-locked in the other half (dependence on speed unknown). The white floor is refilled after scaling.
- **Event spacing x rpm_from/rpm_to, resonances fixed.** The mechanical part is cropped and re-timed by a band-wise
  WSOLA (low <1.05 kHz, 1.05-4.7, 4.7-14 kHz). The time map gives the stretch to the gaps and lets impacts keep
  (a random part of) their own duration. Low-band pulse shapes move by s^k, k in 0..0.8 (structural .. kinematic).
- **Amplitude:** mechanical part x s^a, a in 0.7..1.8 (impulse ~v, rolling noise ~v^1.5, kinematic path ~v^2), a small
  high-frequency tilt, smooth random EQ for unknown band gains (scaled with the size of the change), so spikes gain
  relative weight as the machine slows down. Torque: no effect (load6 and load8 spectra agree).
- **Force:** amplitude ~F^0.13, 3-4 kHz mode ~F^0.055 (contact stiffness), other modes nearly fixed.

Fitted to source data: force exponents (load8 vs load7; amplitude = median over classes after spike removal), the
14 kHz noise boundary and band edges, spike constancy (spike rms per class is equal in load7/load8 within ~10 %).
Speed exponents are priors: no second speed exists among the sources, so the 900 rpm behaviour is unverified.

Checks: class-wise rms/crest/kurtosis and median spectra of simulated vs real (load8 -> load7); near-identity for an
unchanged condition (error 2 % of std); visual check of retimed impacts; and leave-one-domain-out CNN runs (below).
Leave-one-domain-out, `cnn --hold 7`, 1500 iterations (single seed): first version (EQ 0.35, F^0.20) 0.636 -> 0.733;
final version (EQ 0.60, F^0.13) 0.592 -> 0.742. The baseline itself moved by 0.04 between runs, so the gain is clear
but the two versions are not distinguishable. Four invocations used; the other two crashed (CUDA OOM, import error).
This tests the force change only. load6/load8 were not held out; nothing tests the speed change.
