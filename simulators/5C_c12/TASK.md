# Task: write a physics SIMULATOR of a working-condition change for bearing vibration

## The system
Paderborn University (PU) bearing test rig: an electric motor drives a shaft through a torque-measuring shaft;
the test bearing (deep-groove ball bearing type 6203: 8 balls, ball diameter 6.75 mm, pitch diameter 28.55 mm,
contact angle 0) sits in a test module, a load motor sets the torque and a spring/screw sets the radial force.
Vibration is measured by an accelerometer on the bearing module, sampled at 64 kHz; windows of 3200 samples.
Shaft-rate multiples of the fault frequencies (f_r = rpm / 60): outer race (BPFO) 3.05 f_r, inner race (BPFI)
4.95 f_r, ball spin (BSF) 2.00 f_r, cage (FTF) 0.38 f_r. Inner-race faults are amplitude-modulated at f_r;
outer-race faults are fixed in place. Impacts excite structural resonances (several kHz) whose frequencies do NOT
move with speed, while the repetition rate of the impacts does.

## Classes (12, all faulty; label of row i = i // 800)
0. IR_EDM_L1
1. OR_EDM_L1
2. OR_drill_L1
3. IR_engrave_L1
4. OR_engrave_L1
5. IR_pitting_L1
6. OR_pitting_L1
7. OR_drill_L2
8. IR_engrave_L2
9. OR_engrave_L2
10. IR_pitting_L2
11. OR_pitting_L2

## Working conditions (domains)
- load6: 1500 rpm, 0.1 Nm, 1000 N   (source, you have it)
- load7: 1500 rpm, 0.7 Nm, 400 N   (source, you have it)
- load8: 1500 rpm, 0.7 Nm, 1000 N   (source, you have it)
- load9: 900 rpm, 0.7 Nm, 1000 N   <- UNSEEN target
Your data: the load6, load7, load8 domains in `src/` (`load<k>_train.npy`, float32 9600 x 3200, 800 windows per class).
The UNSEEN target domain is load9 (900 rpm, 0.7 Nm, 1000 N); nobody gives you its data. Do not search for or read any other file.

## Why a simulator
A classifier (the benchmark's 1D-CNN, 43.5 k parameters, trained with its standard recipe) will be trained on the
real source windows PLUS your simulated copies of them as they would look under the target condition, and then
tested on real target windows. Today that CNN reaches only ~36 % on this task because it never sees the target
condition. Your job: make the simulated windows look like real load9 windows of the SAME class, using physics of
what changes with the condition (impact repetition rate, modulation rates, amplitudes/energy, signal-to-noise,
transmission/resonance behaviour, slip ...) and what does not. Keep the class information intact.

## Deliverables (in this folder)
1. `shift.py` defining `transform(X, from_cond, to_cond, seed) -> numpy array (n, 3200) float32`.
   X: raw windows (n, 3200) of ONE source domain; from_cond / to_cond: dicts with keys rpm, torque_nm, force_n.
   Rules: numpy, scipy, math only; each output window depends only on its input window, the conditions and the seed
   (randomness allowed, deterministic given seed); no data files, no fitted models; embedded constants allowed
   (keep them few; at most 500 numeric literals). Must handle any from_cond -> to_cond pair, not only yours.
2. `NOTES.md`, 5-25 lines: the physics you simulate, what you fitted to source data (if anything), how you checked it.

## What you may do
Run Python (`"<python>"`, numpy/scipy/pandas/scikit-learn/torch). `"<python>" check.py` validates shift.py.
`"<python>" check.py cnn --hold <k> [--iters 1500]` trains the benchmark CNN on the other source domains, once without
and once with their transformed copies toward load<k>'s condition, and prints the accuracy on load<k> (leave-one-
domain-out check of your simulator for the condition changes that exist among your sources). The GPU and RAM are
shared with other jobs: use mmap loads and run one training job at a time; on a CUDA out-of-memory error wait and retry.
