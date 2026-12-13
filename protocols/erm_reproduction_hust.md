*Condensed for the public release (11 Dec 2026): passages on experiments outside the paper and on the computing environment were removed and the wording was tidied; file names were updated to this repository; hypotheses, rules, dates, numbers and deviations are unchanged.*

# HUSTbearing: task definition, data preparation and ERM reproduction
(written 30 Nov 2026, before any LLM run on HUST and before the HUST ERM reproduction finished)

This protocol covers the dataset, the data preparation and the ERM reproduction.

## Dataset and tasks
HUSTbearing (Zhao, Zio & Shen 2024), a dataset not looked at before this protocol,
DG tasks 17C (sources 65/70/75 Hz -> target 80 Hz), 18C (65/70/80 -> 75), 19C (65/75/80 -> 70), 20C (70/75/80 -> 65).
Table B.2 of the supplement prints 18C as [65, 75, 80] -> 75 (a typo, the target is among its sources); we use
the only consistent reading above. 9 classes (healthy + 4 fault types x 2 sizes).

Data: built by scripts/prepare_hust.py from the authors' raw files, because they did not publish their HUST
windows. Channel X, 1000 windows of 3200 samples per class and condition evenly spaced over the record (overlapping),
first 800 train, last 200 test. Disclosure: to state the shaft speed correctly in the task card, the spectrum of one
healthy record was looked at (65 Hz set -> 64.4 Hz shaft); nothing else of the data was looked at. Our
reproduction of the benchmark's ERM (scripts/erm_reproduction_hust.py) shows how close our windows are to theirs; if it is far from
Table F.5 (ERM avg 88.22), comparisons with the published table are reported but flagged.

Published (Table F.5, avg): ERM 88.22, DDC 86.51, DANN 88.94, DCORAL 89.17, CNN-C 91.05 (best), IEEDGNet 91.02,
CCDG 80.17, DGNIS 76.65. Hardest task 17C (best 76.94).

## Arm (trained on source data only, no target data of any kind)
B1   ERM reproduction (3 seeds, last iteration) and the published table.
