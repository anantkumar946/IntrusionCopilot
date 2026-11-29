# CICIDS2017 — Autoencoder Anomaly Detection Report

- **Random Seed:** `42` | **Input Dim:** `72` | **Latent Dim:** `8`
- **Trained Strictly On Benign Train Rows:** `250,000` (out of `1,451,072` available)
- **Epochs Run:** `30` | **Train Time:** `46.31s` | **Artifact Size:** `0.142 MB`
- **Score Normalization:** `anomaly_score = mse / (mse + threshold)` (exact threshold maps to `0.50`)

## Held-Out Test Performance

- **ROC-AUC:** `0.8975`
- **PR-AUC:** `0.7531`
- **Inference Latency:** `5.76 ms` single-flow median | `4.14 ms` per 1,000 flows

| Operating Point | MSE Threshold | Precision | Recall | F1 | Op. Benign FPR |
|---|---:|---:|---:|---:|---:|
| **Calibrated (`val_f1_optimal_with_fpr_le_0.15`)** | `2.39857` | 0.9137 | 0.5881 | **0.7156** | **1.14%** |
| Unsupervised Benign Val p95 Baseline | `1.34877` | 0.7241 | 0.6409 | 0.6800 | 5.01% |

## Per-Class Flagging Rate at Calibrated Threshold (Test Set)

| Category | Support | Flagged as Anomalous | Flag Rate (FPR for Benign / Recall for Attacks) | Median Anomaly Score |
|---|---:|---:|---:|---:|
| `BENIGN` | 310,945 | 3,543 | 1.14% | 0.0393 |
| `Bot` | 293 | 10 | 3.41% | 0.4107 |
| `DDoS` | 19,202 | 12,211 | 63.59% | 0.5875 |
| `DoS GoldenEye` | 1,542 | 1,103 | 71.53% | 0.5987 |
| `DoS Hulk` | 25,905 | 23,175 | 89.46% | 0.5885 |
| `DoS Slowhttptest` | 784 | 536 | 68.37% | 0.5783 |
| `DoS slowloris` | 806 | 262 | 32.51% | 0.4065 |
| `FTP-Patator` | 890 | 0 | 0.00% | 0.3659 |
| `Heartbleed` | 2 | 2 | 100.00% | 0.5160 |
| `Infiltration` | 5 | 2 | 40.00% | 0.4804 |
| `PortScan` | 13,538 | 16 | 0.12% | 0.1033 |
| `SSH-Patator` | 483 | 176 | 36.44% | 0.4836 |
| `Web Attack - Brute Force` | 221 | 11 | 4.98% | 0.0541 |
| `Web Attack - Sql Injection` | 3 | 0 | 0.00% | 0.4100 |
| `Web Attack - XSS` | 97 | 2 | 2.06% | 0.0519 |
