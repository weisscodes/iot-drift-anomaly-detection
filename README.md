# IoT Anomaly Detection with Threshold Adjustment for Drifting Sensors

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange.svg)
![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)

## Overview

This project compares **Isolation Forest** and an **LSTM autoencoder** for anomaly detection in telemetry from a hydraulic test rig. Both models are trained on normal cycles only and evaluated on 30 chronological splits. A separate threshold is then selected for sensors with signal drift to reduce false alarms.

The work was done for the course "Methodology and Organization of Scientific Research" at Pryazovskyi State Technical University (PSTU).

## Repository Structure

```text
iot-drift-anomaly-detection/
├── data/
│   └── README_data.md             # dataset description and source
├── notebooks/
│   ├── PR4_Everett.ipynb          # model training and statistical tests
│   └── PR5_Everett.ipynb          # threshold adjustment
├── results/
│   ├── audit.csv                  # predictions for 1200 test cycles
│   └── fig_threshold.png
├── src/
│   ├── train_models.py            # training, F1-score, Wilcoxon test
│   └── threshold_adjustment.py    # threshold for drifting sensors
├── Dockerfile
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset

[Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) (UCI, ID 447). The training script downloads it automatically. See [data/README_data.md](data/README_data.md) for details.

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/weisscodes/iot-drift-anomaly-detection.git
cd iot-drift-anomaly-detection
```

**Option 1. Docker**

```bash
docker build -t iot-drift .
docker run --rm iot-drift
```

The container runs the threshold adjustment on the saved predictions. To train the models from scratch:

```bash
docker run --rm iot-drift python src/train_models.py
```

**Option 2. Local environment (Python 3.13)**

```bash
pip install -r requirements.txt
python src/train_models.py
python src/threshold_adjustment.py
```

`train_models.py` overwrites `results/audit.csv`. The random seed is fixed, but LSTM results may differ slightly on other hardware.

## Results

| Model | Mean F1-score | 95% CI | Disparate Impact | \|ΔRecall\| |
| :--- | :---: | :---: | :---: | :---: |
| Isolation Forest | 0.5884 | [0.5123; 0.6646] | 2.4545 | 0.4468 |
| LSTM autoencoder | 0.8940 | [0.8424; 0.9456] | 1.1938 | 0.0255 |
| LSTM autoencoder + adjusted threshold | 0.8952 | [0.8428; 0.9477] | 1.0775 | 0.0072 |

The LSTM autoencoder outperforms Isolation Forest (Wilcoxon signed-rank test, p = 2.66e-06, Cohen's d = 1.41). On drifting sensors the adjusted threshold reduced false alarms from 35 to 15, while missed anomalies rose from 33 to 43.

![Reconstruction error and errors on drifting sensors](results/fig_threshold.png)

## Citation

```bibtex
@misc{everett2026iotdrift,
  author       = {Everett, Margarita},
  title        = {Anomaly Detection in {IoT} Time Series with an {LSTM} Autoencoder and Threshold Adjustment for Drifting Sensors},
  year         = {2026},
  howpublished = {\url{https://github.com/weisscodes/iot-drift-anomaly-detection}}
}
```

## AI Disclosure

Generative AI (Anthropic Claude Opus 5.6) was used to optimize and debug the code and to format the documentation. The author ran the experiments, reviewed and edited all materials, and takes full responsibility for the content.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file. The dataset is distributed by UCI under CC BY 4.0.
