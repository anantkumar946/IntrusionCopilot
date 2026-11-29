# UNSW_NB15 — Autoencoder Anomaly Detection Report

- **Random Seed:** `42` | **Input Dim:** `60` | **Latent Dim:** `8`
- **Trained Strictly On Benign Train Rows:** `43,911` (out of `43,911` available)
- **Epochs Run:** `30` | **Train Time:** `8.24s` | **Artifact Size:** `0.133 MB`
- **Score Normalization:** `anomaly_score = mse / (mse + threshold)` (exact threshold maps to `0.50`)

## Held-Out Test Performance

- **ROC-AUC:** `0.6995`
- **PR-AUC:** `0.6057`
- **Inference Latency:** `5.67 ms` single-flow median | `3.93 ms` per 1,000 flows

| Operating Point | MSE Threshold | Precision | Recall | F1 | Op. Benign FPR |
|---|---:|---:|---:|---:|---:|
| **Calibrated (`val_f1_optimal_with_fpr_le_0.15`)** | `0.24628` | 0.5592 | 0.4436 | **0.4947** | **19.33%** |
| Unsupervised Benign Val p95 Baseline | `0.60538` | 0.6920 | 0.2985 | 0.4171 | 7.34% |

## Per-Class Flagging Rate at Calibrated Threshold (Test Set)

| Category | Support | Flagged as Anomalous | Flag Rate (FPR for Benign / Recall for Attacks) | Median Anomaly Score |
|---|---:|---:|---:|---:|
| `Normal` | 33,756 | 6,525 | 19.33% | 0.2765 |
| `Analysis` | 58 | 4 | 6.90% | 0.1939 |
| `Backdoor` | 57 | 8 | 14.04% | 0.2691 |
| `DoS` | 1,163 | 440 | 37.83% | 0.3918 |
| `Exploits` | 7,041 | 3,662 | 52.01% | 0.5280 |
| `Fuzzers` | 4,321 | 1,094 | 25.32% | 0.2903 |
| `Generic` | 3,399 | 2,889 | 85.00% | 0.7559 |
| `Reconnaissance` | 2,215 | 141 | 6.37% | 0.2296 |
| `Shellcode` | 365 | 26 | 7.12% | 0.3401 |
| `Worms` | 43 | 14 | 32.56% | 0.4367 |
