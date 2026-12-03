# Laboratory prediction with source-to-target transfer learning

This repository contains the minimal, portable implementation of the proposed laboratory-prediction method and its baselines. It separates scientific code from cluster-specific launch scripts and does not include private clinical data, or patient identifiers.

## Repository contents

| Path | Purpose |
|---|---|
| `labpred/preprocessing.py` | Load features and fit preprocessing on training data only |
| `labpred/splitting.py` | Patient-stay-grouped train/test splitting |
| `labpred/transfer_model.py` | LSTM plus tabular prediction model |
| `labpred/transfer_training.py` | Source pretraining and target fine-tuning |
| `labpred/transfer_inference.py` | Classification and regression evaluation |
| `labpred/transfer_experiment.py` | Compose one source-to-target experiment |
| `labpred/benchmarks.py` | RNN, CNN, Transformer, and tabular baselines |
| `runs/` | Generate an experiment matrix, run one matrix row, and summarize results |
| `configs/` | Fixed model hyperparameters used by the runners |
| `tests/` | Standalone tests that require no private data or historical source tree |
| `METHODS.md` | Architecture, training, seed, and validation details |

## Installation

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Data

The code expects an authorized local data directory with this layout:

```text
data/
  apachePredVar.csv
  tmp/
    labHF_features.csv
    labHF_labeled.csv
    vitalPeriodicHF_ts_features_1day.csv
    vitalPeriodicHF_stat_features.csv
```

The repository does not distribute these files. Each researcher must obtain the underlying eICU data and any required access authorization independently.  


