# N-BaIoT Federated Learning Pilot Project

This project implements a real, runnable pilot pipeline for the two-device N-BaIoT sample used in the paper workflow. It is designed for **Step 05** and focuses on correctness, traceability, and reproducibility rather than inflated complexity.

## What this project does
- Loads the 14 sample CSV files from the two selected devices
- Normalizes the `gafgut` typo to `gafgyt` during label parsing
- Builds both **binary** and **multi-class** tasks
- Trains and evaluates:
  - centralized baseline
  - local-only per-device baseline
  - cross-device generalization baseline
  - vanilla FedAvg
  - trust-aware federated aggregation with zero-trust admission checks
- Writes audit-chain logs for federated rounds
- Exports tables to Excel and figures to PNG

## Project structure
- `config.py` — creates runtime configuration and validates required files
- `run_all.py` — runs the full experiment end-to-end
- `src/data_loader.py` — data assembly, label parsing, splits, pooled scaler
- `src/model.py` — lightweight softmax regression implemented in NumPy
- `src/federated.py` — centralized, local, cross-device, FedAvg, trust-aware FL
- `src/security.py` — trust score, zero-trust admission, blockchain-style audit chain
- `src/evaluation.py` — metrics and confusion matrices
- `src/plotting.py` — figures
- `src/excel_export.py` — Excel export
- `outputs/` — generated logs, tables, figures, models, and audit files

## How to run
1. Run `python config.py` once.
2. Run `python run_all.py`.

## Notes
- The current sample is a **two-device pilot setting**.
- The code is structured so a third device can be added by placing its CSV files into `data/raw` and updating the configuration if needed.
- The classifier is intentionally lightweight so the full pipeline runs reliably on the supplied sample and can be audited easily.
