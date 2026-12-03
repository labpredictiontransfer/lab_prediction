# Method and evaluation design

## Proposed model

The proposed method is an LSTM encoder combined with tabular clinical features and a two-layer prediction head.

| Component | Implementation |
|---|---|
| Time-series input | Variable-length sequence with 25 features per time point |
| Sequence processing | Packed sequence; padded observations do not enter the LSTM computation |
| Recurrent encoder | Unidirectional PyTorch LSTM with bias and no projection |
| LSTM dropout | 0.30 between stacked LSTM layers |
| Sequence representation | LSTM output at the last non-padded time point |
| Tabular input | Concatenated with the sequence representation before the prediction head |
| Prediction head | Linear -> dropout 0.50 -> linear scalar output; no hidden activation is applied |
| Classification output | Sigmoid probability |
| Regression output | Unbounded scalar |

## Fixed model hyperparameters

The following values are fixed before a seed experiment and are not retuned inside that experiment. Each of the four source labs uses the same values within a task, subgroup, and target condition.

| Task | Kidney failure | Target | Source sample | LSTM hidden | LSTM layers | FC hidden | Learning rate | Pretraining epochs | Fine-tuning epochs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Classification-abnormal or classification-increase | True or False | BNP or troponin-T | 15,000 | 64 | 2 | 64 | 0.0001 | 64 | 64 |
| Regression | False | BNP | 5,000 | 128 | 2 | 64 | 0.0003 | 16 | 32 |
| Regression | False | troponin-T | 5,000 | 128 | 2 | 64 | 0.0001 | 32 | 64 |
| Regression | True | BNP | 5,000 | 64 | 4 | 64 | 0.0003 | 16 | 32 |
| Regression | True | troponin-T | 5,000 | 128 | 2 | 64 | 0.0001 | 16 | 32 |


## Training procedure

1. Divide observations into patient-stay-disjoint training and test sets.
2. Sample source-lab observations only from the training partition.
3. Fit preprocessing transformations on training data and apply them to test data without refitting.
4. Instantiate a new model and pretrain all parameters on the source task.
5. Keep the same pretrained model, freeze the LSTM, and fine-tune both linear prediction layers on the target task.
6. Evaluate once on the held-out target test set.

Training uses Adam, batch size 32, no early stopping, no learning-rate scheduler, no weight decay beyond the Adam default, and no gradient clipping.
Classification uses weighted random sampling and binary cross-entropy; regression uses mean squared error. The primary metrics are AUC for classification and MSE for regression.

## Seed roles

| Seed | What it changes |
|---|---|
| `split_seed` | The patient-stay-grouped train/test membership |
| `source_sampling_seed` | The source observations sampled from the training partition |
| `training_seed` | Python, NumPy, PyTorch, and CUDA random states, including initialization, dropout, and classification sampling |

## Train/test splitting

Grouping is performed by `patientunitstayid`, so one ICU stay cannot appear in both training and test sets.

## Baselines

The baseline runner contains eight model families:

1. RNN without source pretraining;
2. temporal CNN;
3. temporal Transformer;
4. tabular neural network;
5. logistic regression for classification or Lasso for regression;
6. random forest;
7. support vector machine;
8. AdaBoost.


