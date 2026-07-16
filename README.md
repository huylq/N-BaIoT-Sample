# N-BaIoT Federated Poisoning Experiments

This repository implements a reproducible nine-client N-BaIoT experiment for
binary benign/malicious classification.  The model remains the NumPy
`SoftmaxRegressor`; with 115 features and two output classes, every client update
has exactly `115 x 2 + 2 = 232` coordinates.

## Implemented scenarios

| Scenario | Aggregation / defense | Label-flip attack |
|---|---|---|
| S1 | centralized, local-only, clean FedAvg, full trust | no |
| S2 | coordinate mean (`theta += mean(delta_k)`) | yes |
| S2m | coordinate-wise median | yes |
| S3 | mean reference + self-reported loss + no memory | yes |
| S4 | median reference + verifiable-only score + EMA/strike memory | yes |

The three S4 ablations (`minus_CT1`, `minus_verif`, `minus_CT3`) and experiment
groups G0-G4 are configured in `config.py`.  Ecobee is validated as permanently
honest.  Poisoning changes only malicious-client training labels; validation,
per-device test sets, and the pooled global test set always remain clean.

## Data

The default configuration reads `data/dataset20000/*.csv`: 180,000 rows from
nine devices, with 10,000 benign and 10,000 malicious samples per device.
Ennio and Samsung correctly contain Gafgyt attacks only.  Splits are stratified
70/15/15 per device, and the scaler is fit on the pooled training partitions.

## Run order

Install dependencies into an environment, then run G0 first:

```powershell
python -m pip install -r requirements.txt
python run_experiments.py --groups G0
```

G0 uses all five configured seeds and 50 federated rounds.  It exports the clean
cosine distribution, update-norm distribution, and nine trust trajectories.
Review these diagnostics before launching attack groups:

```powershell
python run_experiments.py --groups G1 G2 G3 G4
```

The default command without `--groups` also runs G0 only.  Useful controlled
overrides include `--seeds`, `--rounds`, `--config <schema-v2.json>`, and
`--no-models`.

Each run is isolated under `outputs/runs/run_<timestamp>/` and contains:

- hash-chained JSONL audit logs with hashed flagged updates;
- model checkpoints;
- diagnostic, attribution, robustness, and rho-boundary figures as applicable;
- `experiment_results.xlsx` with seed runs, mean/std, attribution, rho sweep,
  and ablation sheets;
- the exact runtime configuration and a JSON summary.

`run_all.py` remains as a single-seed S1 compatibility entry point.  The main
G0-G4 workflow is `run_experiments.py`.
