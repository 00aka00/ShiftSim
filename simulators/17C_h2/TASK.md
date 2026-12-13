# Task: write a physics SIMULATOR of a working-condition change for bearing vibration

## The system
HUSTbearing test rig (Huazhong University of Science and Technology): a Spectra-Quest mechanical fault simulator -
speed controller, motor, shaft, an acceleration sensor, the test bearing, data acquisition board. Test bearing type
ER-16K deep-groove ball bearing: 9 balls, ball diameter 7.94 mm, pitch diameter 38.52 mm, contact angle 0.
Vibration (one accelerometer channel) sampled at 25.6 kHz; windows of 3200 samples (0.125 s).
The working condition is the motor's SET frequency (Hz); the load is constant. The shaft rotation frequency is
f_r = about 0.99 x set frequency (2-pole motor, ~1 % slip). Shaft-rate multiples of the fault frequencies:
outer race (BPFO) 3.57 f_r, inner race (BPFI) 5.43 f_r, ball spin (BSF) 2.32 f_r, cage (FTF) 0.40 f_r.
Inner-race faults are amplitude-modulated at f_r; outer-race faults are fixed in place; ball faults modulate at the
cage rate. Impacts excite structural resonances whose frequencies do NOT move with speed, while the impact
repetition rate does.

## Classes (9; label of row i = i // 800)
0. healthy
1. inner_medium
2. inner_severe
3. outer_medium
4. outer_severe
5. ball_medium
6. ball_severe
7. combo_medium
8. combo_severe
Fault sizes: inner/outer race 0.15 mm (medium), 0.3 mm (severe); ball 0.25 mm (medium), 0.5 mm (severe);
"combo" = inner AND outer race fault. All speeds of one health state come from the same bearing.

## Working conditions (domains)
- 65 Hz: motor set frequency 65 Hz (shaft about 64.3 Hz), constant load, cond {'set_hz': 65, 'rpm': 3861.0}   (source, you have it)
- 70 Hz: motor set frequency 70 Hz (shaft about 69.3 Hz), constant load, cond {'set_hz': 70, 'rpm': 4158.0}   (source, you have it)
- 75 Hz: motor set frequency 75 Hz (shaft about 74.2 Hz), constant load, cond {'set_hz': 75, 'rpm': 4455.0}   (source, you have it)
- 80 Hz: motor set frequency 80 Hz (shaft about 79.2 Hz), constant load, cond {'set_hz': 80, 'rpm': 4752.0}   <- UNSEEN target
Your data: the 65 Hz, 70 Hz, 75 Hz domains in `src/` (`f<hz>_train.npy`, float32 7200 x 3200, 800 windows per class).
Windows of one class and domain come from ONE 10.2 s recording and overlap, so neighbouring rows are near-duplicates.
The UNSEEN target domain is 80 Hz; nobody gives you its data. Do not search for or read any other file.

## Why a simulator
A classifier (the benchmark's 1D-CNN, 43.5 k parameters, trained with its standard recipe) will be trained on the
real source windows PLUS your simulated copies of them as they would look under the target condition, and then
tested on real target windows. Today that CNN reaches only ~65 % on this task because it never sees the target
condition. Your job: make the simulated windows look like real 80 Hz windows of the SAME class, using physics of
what changes with the condition (impact repetition rate, modulation rates, amplitudes/energy, signal-to-noise,
transmission/resonance behaviour, slip ...) and what does not. Keep the class information intact.

## Deliverables (in this folder)
1. `shift.py` defining `transform(X, from_cond, to_cond, seed) -> numpy array (n, 3200) float32`.
   X: raw windows (n, 3200) of ONE source domain; from_cond / to_cond: dicts with keys set_hz (motor set frequency)
   and rpm (nominal shaft speed, 59.4 x set_hz).
   Rules: numpy, scipy, math only; each output window depends only on its input window, the conditions and the seed
   (randomness allowed, deterministic given seed); no data files, no fitted models; embedded constants allowed
   (keep them few; at most 500 numeric literals). Must handle any from_cond -> to_cond pair, not only yours.
2. `NOTES.md`, 5-25 lines: the physics you simulate, what you fitted to source data (if anything), how you checked it.

## What you may do
Run Python (`"<python>"`, numpy/scipy/pandas/scikit-learn/torch). `"<python>" check.py` validates shift.py.
`"<python>" check.py cnn --hold <hz> [--iters 1500]` trains the benchmark CNN on the other source domains, once without
and once with their transformed copies toward that domain's condition, and prints the accuracy on it (leave-one-
domain-out check of your simulator for the condition changes that exist among your sources). The GPU and RAM are
shared with other jobs: use mmap loads and run one training job at a time; on a CUDA out-of-memory error wait and retry.
