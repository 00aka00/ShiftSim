# ShiftSim

Code, simulators and results for the paper

> C. Lin, "ShiftSim: LLM-Written Physical Simulators for Fault Diagnosis Under Unseen Operating Conditions," submitted to IEEE ISIE 2027.

A fault diagnosis model trained at a few speeds and loads loses accuracy at a new operating condition. In ShiftSim, an LLM agent receives the machine specifications, data from the known (source) conditions and the nominal value of the new (target) condition. It writes a Python simulator that turns real source samples into training samples for the target condition, checked on source data only. The benchmark 1-D CNN is then trained on the real and the simulated samples, with its architecture and training unchanged.

Target accuracy (%), mean over seeds 8–15:

| Task | Change of condition | ERM | Best DG method | ShiftSim |
|---|---|---|---|---|
| PU 5C | speed 1500 → 900 r/min | 39.2 | 38.3 | 46.8–75.9 (4 sets) |
| PU 7C | radial force 1000 → 400 N | 47.1 | 52.6 | 60.1–72.9 (3 sets) |
| HUST 17C | motor frequency 65–75 → 80 Hz | 70.2 | 70.1 | 84.5 |
| HUST 20C | motor frequency 70–80 → 65 Hz | 70.9 | 73.6 | 94.4 |

A set is four simulators written by four independent agents.

The HUST results use accelerometer axis X, for which the simulators were written. Applied unchanged to axes Y and Z, they changed ERM by −7.6 and +10.3 points on 17C and by +5.1 and −3.7 points on 20C (seeds 8–10, `scripts/hust_axes.py`).

## Contents

| Folder | Content |
|---|---|
| `scripts/` | data preparation, training and analysis, one script per experiment |
| `simulators/` | 38 folders, one per agent: task file, self-check, simulator and the agent's notes |
| `protocols/` | the plan of each experiment, written before it was run |
| `results/` | test-set predictions of every trained CNN and the output of each analysis |
| `audit/` | each agent's conversation and the scripts that kept target data away from the agents |
| `third_party/` | the files used from the official code of the DG benchmark by Zhao et al. (MIT license) |
| `data/` | HUST download list and checksums of the prepared data; the datasets are not included |

## Quick start

```
pip install -r requirements.txt
python scripts/hust_confirmation.py analyse
python scripts/make_figures.py
```

The first command prints the HUST results and the tests of Table III from the stored predictions. The second writes Figs. 3–7 to `figures/`; only Fig. 7 needs the prepared HUST data. Both run on a CPU in a few minutes.

## Scripts

Run every script from the repository root. A script's protocol in `protocols/` and its stored output in `results/` or `results/summaries/` carry the script's name; `pu_agents_set_a.py` follows `pu_set_a.md`, and `pu_genaug_x2.py` follows `pu_baselines.md`.

| In the paper | Script |
|---|---|
| ERM reproduction of the benchmark | `erm_reproduction_pu.py`, `erm_reproduction_hust.py` |
| PU set A; single simulators vs. their mix (Fig. 5) | `pu_agents_set_a.py`, `pu_set_a_single_vs_mix.py` |
| Resample, GenAug, GenAug×2 on PU | `pu_baselines.py`, `pu_genaug_x2.py` |
| TSM-mix on PU | `pu_tsm_mix.py` |
| PU 5C sets B, C, D | `pu_5c_set_b.py`, `pu_5c_rerun_check.py`, `pu_5c_sets_c_d.py` |
| PU 7C sets B, C | `pu_7c_sets_b_c.py` |
| HUST confirmation (Table III) | `hust_confirmation.py` |
| GenAug-tuned (Fig. 4, Table III) | `genaug_tuned.py` |
| DG methods and DG + ShiftSim (Table III) | `dg_rerun.py` |
| Spectral comparison (Figs. 6, 7) | `spectral_fidelity.py` |
| ERM and ShiftSim on the other HUST accelerometer axes | `hust_axes.py` |
| Search of the agent logs for target data | `audit_logs.py` |
| Repeatability of deterministic training | `determinism_check.py` |
| Agent time and tokens | `agent_cost.py` |
| Figs. 3–7 | `make_figures.py` |

Table II collects the means printed in `results/summaries/`.

## Data

Both datasets are public. Prepared data are written to the folder in the environment variable `SHIFTSIM_DATA` (default `data/prepared`); `data/checksums.sha256` lists their SHA-256.

**PU (5C, 7C).** Download `C-PUdata12.mat` from the data link of the [DG benchmark](https://github.com/CHAOZHAO-1/Domain-generalization-fault-diagnosis-benchmark) into `data/dgfd/` and run `python scripts/prepare_pu.py`. This is the file and split of the benchmark: 12 classes, 3200-point samples at 64 kHz, 800 training and 200 test samples per class and condition.

**HUST (17C, 20C).** The [HUSTbearing dataset](https://github.com/CHAOZHAO-1/HUSTbearing-dataset) was recorded by the benchmark authors, who did not publish their prepared samples. Run `python scripts/prepare_hust.py download` (36 raw files, about 450 MB) and `python scripts/prepare_hust.py build`. This takes channel X at 25.6 kHz, 1000 evenly spaced 3200-point samples per class and motor frequency, the first 800 for training and the last 200 for testing.

Then `python scripts/link_sources.py` gives each agent folder its source data in `src/`.

## Retraining

Training used Python 3.9, PyTorch 2.5.1 with CUDA 12.1 and one laptop GPU; one run of 5000 iterations took 6–9 minutes. `SHIFTSIM_PYTHON` can point to a separate Python with CUDA. The `run` and `train` commands skip runs whose predictions exist in `results/predictions/`; move that folder away to retrain from scratch.

The first PU runs used non-deterministic GPU kernels, so PU reruns can differ by a few points. HUST runs and all later runs are deterministic and give identical predictions.

The `make` commands of `pu_agents_set_a.py` and `hust_confirmation.py` create agent folders and would overwrite the released task files.

## Simulators

Each folder in `simulators/` is named `<task>_<agent>`. `TASK.md` and `check.py` were given to the agent; `shift.py` and `NOTES.md` were written by it (Claude Opus 5.5). `TASK.md` and `check.py` are kept as the agents received them, so they refer to the folder `runs/shiftsim/` used at the time.

| Task | Set A | Set B | Set C | Set D |
|---|---|---|---|---|
| PU 5C | c1–c4 | c5–c8 | c9–c12 | c13–c16 |
| PU 7C | c1–c4 | c5, c6, c8, c13 | c9–c12 | – |
| HUST 17C | h2, h3, h4, h9 | – | – | – |
| HUST 20C | h5–h8 | – | – | – |

Agents 7C_c7 and 17C_h1 saw results derived from target data and were replaced by 7C_c13 and 17C_h9.

Every simulator has the same interface:

```python
def transform(X, from_cond, to_cond, seed) -> np.ndarray   # X: (n, 3200) samples of one source condition
```

To try one after preparing the data:

```
cd simulators/20C_h8
python check.py                  # interface checks and time per sample
python check.py cnn --hold 70    # CNN with and without the simulator, tested on the held-out 70 Hz condition
```

## Result files

`results/predictions/<task>_<method>_s<seed>.npz` holds the softmax output of one trained CNN on the target test set (key `test`); the true label of row i is i // 200. Single simulators used seeds 8–10, everything else seeds 8–15.

| Code | Method |
|---|---|
| `erm`, `ermdet` | ERM; `ermdet` is the deterministic PU rerun |
| `g1`, `g1naive` | Resample |
| `hmix` | TSM-mix |
| `g2`, `g2generic` / `g2x2` / `g2t` | GenAug / GenAug×2 / GenAug-tuned |
| `c1`…`c16`, `h1`…`h9` | one simulator alone |
| `mix1234`, `mix`, `mixB`, `mixC`, `mixD` | ShiftSim with set A (PU, HUST) and sets B–D |
| `combo*` | ShiftSim + GenAug |
| `ermY`, `ermZ`, `mixY`, `mixZ` | ERM and ShiftSim on axis Y or Z of HUST (seeds 8–10) |
| `dcoral`, `cnnc`, `dgnis`, `*_mix` | DG methods, and DG method + ShiftSim |

Other codes are reruns and checks described in the protocols.

## Records

`protocols/` holds the plan of each experiment, written before the run; later decisions are dated addenda. `audit/agent_transcripts/` holds each agent's full conversation with time stamps and token counts, and `audit/isolation/` the scripts that moved target data, other simulators and results out of the agents' reach. Local paths in these files are replaced by placeholders such as `<repo>`.

## License

Scripts and simulators: MIT ([LICENSE](LICENSE)). `third_party/dgfd_benchmark/`: MIT, Zhao, Zio and Shen, with its own license file. The PU and HUST datasets are not redistributed.

## Citation

```
@inproceedings{lin2027shiftsim,
  author    = {Lin, Chenbo},
  title     = {{ShiftSim}: {LLM}-Written Physical Simulators for Fault Diagnosis Under Unseen Operating Conditions},
  booktitle = {Proc. IEEE Int. Symp. Ind. Electron. (ISIE)},
  year      = {2027},
  note      = {submitted}
}
```
