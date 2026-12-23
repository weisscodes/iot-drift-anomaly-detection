# Dataset

**Name:** Condition Monitoring of Hydraulic Systems (UCI Machine Learning Repository, ID 447)

**Source:** https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

**DOI:** https://doi.org/10.24432/C5CW21

**License:** CC BY 4.0

The dataset contains 2205 load cycles of a hydraulic test rig, 60 seconds each. Only the 1449 cycles recorded in stable conditions are used.

| File | Content | Used as |
| :--- | :--- | :--- |
| `PS1.txt`, `PS2.txt`, `PS3.txt` | pressure | model input |
| `FS1.txt` | volume flow | model input |
| `EPS1.txt` | motor power | model input |
| `TS1.txt` | oil temperature | drift estimate |
| `profile.txt` | condition of components | labels |

A cycle is labelled as an anomaly if the valve condition is 80 % (severe lag) or 73 % (close to total failure).

`src/train_models.py` downloads the archive to this folder.
