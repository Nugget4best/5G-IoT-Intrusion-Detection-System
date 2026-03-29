# Enhanced Network Security Architecture for 5G-IoT using Ensemble Machine Learning for Intrusion Detection

An enhanced machine learning-based Intrusion Detection System (IDS) for securing 5G-enabled IoT environments. This project implements an ensemble approach combining Random Forest and XGBoost classifiers, optimized with Particle Swarm Optimization (PSO), to detect network intrusions across 34 attack types.

## Overview

As 5G networks integrate with IoT ecosystems, new security vulnerabilities emerge. This project develops an IDS that:

- Classifies IoT network traffic as **benign or malicious** (binary classification)
- Identifies **attack groups** across 7 categories: DDoS, DoS, Mirai, Recon, Spoofing, Web-based, and BruteForce
- Detects **individual attack types** among 34 distinct classes
- Uses **ensemble learning** (Stacking and Voting) to combine RF and XGBoost for robust detection
- Applies **Particle Swarm Optimization** for hyperparameter tuning

## Dataset

**CICIoT-2023** from the University of New Brunswick / Canadian Institute for Cybersecurity:
- 46M+ samples across 169 CSV files
- 34 attack types from 105 heterogeneous IoT devices
- We use a stratified 6% subset (~2.9M samples) for computational efficiency

See [`data/README.md`](data/README.md) for download instructions.

## Methodology

```
CICIoT-2023 Dataset
        |
   Data Sampling (stratified 6%)
        |
   Exploratory Data Analysis
        |
   Preprocessing
   - Zero-variance feature removal
   - Z-score outlier detection (|z| > 3)
   - MinMax normalization
        |
   Feature Selection
   - Pearson correlation (threshold >= 0.7)
   - Mutual Information (threshold >= 0.1)
   - 47 features -> 16 selected
        |
   Model Training
   - Random Forest
   - XGBoost
   - Stacking Ensemble (RF + XGBoost + LR meta)
   - Voting Ensemble (soft voting)
        |
   PSO Hyperparameter Optimization
        |
   Evaluation
   - Accuracy, Precision, Recall, F1-macro, ROC-AUC
   - Binary / Group / Multiclass classification
```

## Project Structure

```
├── README.md
├── requirements.txt
├── LICENSE
├── data/
│   └── README.md              # Dataset download instructions
├── notebooks/
│   ├── 01_data_sampling.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_feature_selection.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_hyperparameter_pso.ipynb
│   └── 07_evaluation.ipynb
├── src/
│   ├── data_loader.py         # Data loading and sampling
│   ├── preprocessing.py       # Cleaning and normalization
│   ├── feature_selection.py   # Pearson + MI feature selection
│   ├── models.py              # RF, XGBoost, Stacking, Voting
│   ├── pso_optimizer.py       # PSO hyperparameter optimization
│   └── evaluation.py          # Metrics and visualization
└── results/
    └── figures/
```

## Installation

```bash
git clone https://github.com/Nugget4best/5G-IoT-Intrusion-Detection-System.git
cd 5G-IoT-Intrusion-Detection-System
pip install -r requirements.txt
```

## Usage

1. Download the CICIoT-2023 dataset (see `data/README.md`)
2. Run the notebooks in order:

```bash
jupyter notebook notebooks/
```

Each notebook is self-contained with explanations and visualizations.

## Key Technologies

- Python 3.11+
- scikit-learn, XGBoost
- pandas, NumPy
- matplotlib, seaborn
- Jupyter Notebook

## Classification Levels

| Level | Classes | Description |
|-------|---------|-------------|
| Binary | 2 | Attack vs. Benign |
| Group | 8 | DDoS, DoS, Mirai, Recon, Spoofing, Web, BruteForce, Benign |
| Multiclass | 34 | Individual attack types + BenignTraffic |

## Attack Categories

| Group | Attacks | Description |
|-------|---------|-------------|
| DDoS | 12 | Distributed flooding attacks (SYN, UDP, TCP, ICMP, HTTP, etc.) |
| DoS | 4 | Single-source denial of service |
| Mirai | 3 | IoT botnet variants |
| Recon | 5 | Network scanning and probing |
| Spoofing | 2 | DNS spoofing, ARP poisoning |
| Web | 6 | XSS, SQL injection, backdoor, etc. |
| BruteForce | 1 | Dictionary-based credential attacks |
| Benign | 1 | Normal network traffic |

## References

- Neto, E.C.P. et al. (2023). "CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment." *Sensors*, 23(13), 5941.

## Author

**Afis Adedayo Akande**
- B.Tech Electrical & Electronics Engineering, LAUTECH
- Member, IEEE | Graduate Member, NSE

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.
