# ML Laboratory

A reproducible machine-learning laboratory. It includes:

- **Exploratory data analysis (EDA):** size, types, missing values, duplicates, statistics, target distributions, feature distributions, correlations;
- **algorithms implemented from scratch with NumPy** (models, preprocessing, statistics);
- **model training and tuning:** holdout evaluation, repeated stratified K-fold cross-validation with confidence intervals, grid search;
- **model comparison:** identical train/test splits and preprocessing within each experiment, a multi-dataset benchmark, Friedman test and pairwise Wilcoxon with Holm correction;
- **pipelines for real tabular data:** missing-value imputation, one-hot encoding, schema validation, CSV training;
- **experiment tracking:** TOML configs, timestamped run directories, git commit and package versions, saved models and a `predict` command;
- **scikit-learn baselines** for independent checks;
- CSV/JSON results, PNG figures, Markdown reports;
- unit and integration tests, and a GitHub Actions CI workflow.

## Quick start

```bash
python -m pip install -e '.[dev]'
ml-lab all
```

Or with a config file:

```bash
ml-lab --config configs/default.toml all
ml-lab --config configs/quick.toml all   # faster: 3 folds, 1 repeat, one benchmark dataset
```

Without installing the package:

```bash
PYTHONPATH=src python -m ml_lab all
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m ml_lab all
```

## CLI

```bash
ml-lab eda --dataset iris
ml-lab eda --dataset wine
ml-lab eda --dataset breast_cancer
ml-lab eda --dataset diabetes
ml-lab eda --csv data/my_data.csv --target target --task classification

ml-lab classification --dataset iris
ml-lab classification --dataset wine
ml-lab classification --dataset breast_cancer
ml-lab classification --dataset digits
ml-lab classification --dataset synthetic

ml-lab regression --dataset diabetes
ml-lab regression --dataset synthetic

ml-lab clustering --dataset synthetic
ml-lab clustering --dataset iris

ml-lab benchmark --datasets iris wine breast_cancer --cv 5 --repeats 3

ml-lab tabular --csv examples/toy_classification.csv --target target --task classification

ml-lab runs
ml-lab predict --model <run>/models/classification_best.joblib --data examples/iris_sample.csv --output predictions.csv

ml-lab all
ml-lab test
```

Global parameters are passed before the command:

```bash
ml-lab --config configs/default.toml --reports-dir reports --random-state 42 --no-track all
```

For CSV regression targets, use `--task regression`.

## Configuration

`configs/default.toml` documents every option; `configs/quick.toml` is a fast preset.

```toml
[data]
classification_dataset = "iris"
regression_dataset = "diabetes"
clustering_dataset = "synthetic"

[evaluation]
cv_folds = 5
n_repeats = 3
test_size = 0.25
confidence = 0.95

[benchmark]
datasets = ["iris", "wine", "breast_cancer"]
n_repeats = 3

[run]
reports_dir = "reports"
random_seed = 42
track_runs = true
save_models = true
```

Unknown sections or keys are rejected with a clear error. CLI flags override config values.

## Run tracking

Every experiment command creates `reports/runs/<timestamp>_<git-hash>/` (unless `--no-track`):

- `environment.json` — timestamp, Python, platform, package versions, git commit/branch/dirty state, command and config;
- `report.md` / `benchmark.md` / `eda_*.md` / `tabular_*.md`;
- results in CSV and JSON;
- `figures/*.png`;
- `models/*.joblib` for the best model of each experiment.

`reports/latest_run.txt` points to the newest run. `ml-lab runs` prints all runs with their git hash and best models, which makes comparing past experiments convenient.

Saved artifacts can be used directly:

```bash
ml-lab predict --model reports/runs/<run>/models/classification_best.joblib \
                 --data examples/iris_sample.csv \
                 --output predictions.csv
```

## Algorithms implemented from scratch

| Area | Implementations |
|---|---|
| Linear regression | `LinearRegressionScratch`, `LinearRegressionGDScratch`, `RidgeRegressionScratch` |
| Classification | `LogisticRegressionScratch`, `KNNClassifierScratch`, `GaussianNBScratch`, `DecisionTreeClassifierScratch`, `MLPClassifierScratch` |
| Regression | `KNNRegressorScratch`, `DecisionTreeRegressorScratch` |
| Clustering | `KMeansScratch` with k-means++, repeated restarts, empty-cluster handling |
| Dimensionality reduction | `PCAScratch` via SVD with explained variance ratios |
| Imputation | `SimpleImputerScratch` (mean/median/most frequent/constant), `IterativeImputerScratch` (round-robin regression) |
| Encoding | `OneHotEncoderScratch` |
| Composition | `Pipeline`, `ColumnTransformerScratch` |
| Model selection | `KFold`, `StratifiedKFold`, `cross_validate`, `repeated_cross_validate`, `grid_search` |
| Statistics | Student-t confidence intervals, Friedman test, pairwise Wilcoxon, Holm-Bonferroni |

Public re-exports are available in `ml_lab.algorithms`.

### Metrics

- Classification: accuracy, precision, recall, F1 (`macro`, `micro`, `weighted`, `binary`), confusion matrix, classification report, ROC AUC (binary and one-vs-rest multiclass), ROC curves.
- Regression: MAE, MSE, RMSE, R².
- Clustering: inertia, silhouette, adjusted Rand index.
- Scratch training saves `loss_history_` where applicable.

## Working with real data

- `SimpleImputerScratch` handles numeric and categorical missing values;
- `IterativeImputerScratch` models each incomplete feature from the others with round-robin ridge regressions;
- `OneHotEncoderScratch` encodes categories, with optional first-category dropping and unknown-category handling;
- `Pipeline` chains preprocessing and an estimator (scratch or scikit-learn);
- `ColumnTransformerScratch` applies different steps to numeric and categorical columns;
- `validate_tabular` checks empty data, duplicate columns, missing targets, single-class targets, non-numeric regression targets, unsupported dtypes, constant columns and excessive missingness;
- `ml-lab tabular` trains and compares all models on a CSV file with mixed types and missing values.

## Statistical comparison

- every experiment reports holdout metrics plus **repeated K-fold CV** (default 5 folds × 3 repeats) with **95% Student-t confidence intervals**;
- the benchmark ranks models per dataset and averages ranks (1 = best);
- the **Friedman test** checks whether at least one model differs overall;
- **pairwise two-sided Wilcoxon signed-rank tests** with **Holm correction** are shown in a significance heatmap (`*` = adjusted p < 0.05).

Honest caveat: with only 3 benchmark datasets, the smallest possible Wilcoxon p-value is 0.25, so pairwise significance is essentially unreachable after correction. The Friedman test and the ranking are still informative; add more datasets for stronger pairwise claims.

## Experiments

### Classification

- train/test split 75% / 25%, `random_state=42`, stratified;
- repeated 5-fold stratified CV on the training set;
- scratch models + sklearn baselines: KNN, Logistic Regression, GaussianNB, Decision Tree, Random Forest, Gradient Boosting, SVM RBF, LDA;
- metrics: holdout accuracy / F1 / ROC AUC, CV F1 macro with CI, fit/predict time;
- selection by mean CV F1 macro (holdout F1 as fallback);
- confusion matrix, ROC curves and CV comparison figures;
- outputs: `classification_results.{csv,json}`, `classification_best_model.json`, `classification_report_best.json`, `classification_confusion_matrix.csv`, `models/classification_best.joblib`, `figures/classification_*.png`.

### Regression

- train/test split 75% / 25%, `random_state=42`;
- repeated 5-fold CV on the training set;
- scratch OLS, Ridge, Gradient Descent, KNN, Decision Tree + sklearn Linear Regression, Ridge, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR;
- metrics: holdout MAE/MSE/RMSE/R² and CV RMSE/R² with CI;
- selection by mean CV RMSE (holdout RMSE as fallback);
- prediction/residual plots and CV comparison;
- outputs: `regression_results.{csv,json}`, `regression_best_model.json`, `models/regression_best.joblib`, `figures/regression_*.png`.

### Clustering

- synthetic Gaussian blobs (or Iris);
- `StandardScaler`;
- `KMeansScratch` vs `sklearn.cluster.KMeans`;
- inertia, silhouette, adjusted Rand index;
- k-sweep over k=2..9 with inertia/silhouette plots and a suggested k;
- cluster visualization with `PCAScratch` when there are more than two features;
- outputs: `clustering_results.{csv,json}`, `clustering_best_model.json`, `clustering_k_sweep.csv`, `models/clustering_best.joblib`, `figures/clustering_*.png`.

### Multi-dataset benchmark

- every classification model on Iris, Wine and Breast Cancer;
- repeated stratified CV with scaling inside each fold;
- per-dataset ranks averaged across datasets;
- Friedman test, pairwise Wilcoxon + Holm, significance heatmap;
- outputs: `benchmark_results.{csv,json}`, `benchmark_ranking.csv`, `benchmark_significance.{csv,json}`, `benchmark.md`, `figures/benchmark_*.png`.

### Tabular CSV

```bash
ml-lab tabular --csv examples/toy_classification.csv --target target --task classification --imputation median
```

- schema validation and a warning profile;
- median/mean/iterative numeric imputation, most-frequent categorical imputation, one-hot encoding, scaling;
- all models, repeated CV with the preprocessing fitted inside each fold;
- Markdown report, figures, saved best model;
- outputs: `tabular_<name>_results.{csv,json}`, `tabular_<name>.md`, `models/tabular_<name>_best.joblib`, `figures/tabular_<name>_*.png`.

### EDA

For bundled and CSV data:

- `eda_<name>.md`
- `eda_<name>_profile.json`
- `figures/eda_<name>_{distributions,correlation,target}.png`

## Last `ml-lab all` run

Results from the last local run; exact numbers are regenerated in the run directory. `random_state=42` and fixed model seeds make the run deterministic. Runtime was about 75 seconds on this machine.

### Classification / Iris

Best by repeated CV F1 macro: **`sklearn LDA`** — holdout accuracy **1.000**, holdout F1 **1.000**, ROC AUC **1.000**, CV F1 **0.9697 ± 0.0202** (95% CI).

Best scratch models (tied at CV F1 **0.9641**): `KNNClassifierScratch` (±0.0184) and `LogisticRegressionScratch` (±0.0190); scratch logistic regression holdout F1 was **0.9487**.

### Regression / Diabetes

Best by repeated CV RMSE: **`RidgeRegressionScratch` (alpha=1)** — holdout RMSE **53.32**, R² **0.4859**, MAE **41.51**, CV RMSE **55.52 ± 2.10**.

### Clustering / synthetic blobs

`KMeansScratch` and sklearn KMeans both recovered the 4 clusters: adjusted Rand **1.000**, silhouette **0.8694**, inertia **7.516**; the k-sweep also suggests k=4.

### Multi-dataset benchmark

Friedman test: chi-square **21.37**, p **0.0452** (3 datasets × 13 models) — evidence that at least one model differs overall. Top mean rank: **`Logistic Regression scratch`** (rank **3.17**, mean F1 **0.9703**), followed by `sklearn SVM RBF` (3.33) and `sklearn LDA` (3.67, highest mean F1 **0.9732**). No pair was significant after Holm correction, which is expected with only 3 datasets.

## Structure

```text
src/ml_lab/
  algorithms.py          # re-exports scratch algorithms
  base.py                # estimator base classes
  clustering.py          # KMeansScratch
  config.py              # TOML config dataclasses
  datasets.py            # synthetic + sklearn datasets, Dataset
  decomposition.py       # PCAScratch
  eda.py                 # profiling + plots + markdown
  encode.py              # OneHotEncoderScratch
  impute.py              # SimpleImputerScratch, IterativeImputerScratch
  knn.py                 # KNN classifier/regressor
  linear_model.py        # linear + logistic regression
  metrics.py             # metrics incl. ROC AUC / ROC curves
  model_selection.py     # KFold, StratifiedKFold, cross_validate, repeated_cross_validate, grid_search
  naive_bayes.py         # Gaussian Naive Bayes
  neural_network.py      # MLP from scratch
  pipeline.py            # Pipeline, ColumnTransformerScratch
  plotting.py            # comparison/confusion/ROC/regression/clustering/benchmark/significance plots
  preprocessing.py       # scaler, shape checks, softmax/sigmoid
  reporting.py           # Markdown report rendering
  schema.py              # tabular data validation
  stat_tools.py          # confidence intervals, Friedman, Wilcoxon, Holm
  tabular.py             # preprocessing builder for mixed CSV data
  tracking.py            # run directories, environment capture, model save/load/predict
  tree.py                # CART decision trees
  experiments/
    benchmark.py
    classification.py
    clustering.py
    core.py              # shared holdout + repeated CV evaluation
    eda_experiment.py
    regression.py
    tabular.py
  cli.py

configs/                  # default.toml, quick.toml
examples/                 # sample CSVs
tests/                    # unit + integration-style tests
reports/                  # generated artifacts (git-ignored)
data/                     # local CSV/datasets
.github/workflows/ci.yml  # lint + tests on GitHub Actions
```

## Add your own algorithm

1. Implement `fit` / `predict`; add `predict_proba` for probabilistic classification.
2. Inherit from `BaseClassifier` or `BaseRegressor` if useful.
3. Test it on a simple example where the answer is known in advance.
4. Add it to `build_classification_models`, `build_regression_models`, or the clustering experiment.
5. Reuse the shared `evaluate_models` core so it gets the same split, preprocessing and CV.
6. Add tests. Do not modify test data just to make a check pass; fix the underlying error.

## Add your own dataset

### CSV

```bash
ml-lab eda --csv data/my_data.csv --target target --task classification
ml-lab tabular --csv data/my_data.csv --target target --task classification
```

Regression:

```bash
ml-lab eda --csv data/my_data.csv --target target --task regression
ml-lab tabular --csv data/my_data.csv --target target --task regression
```

Numeric columns are imputed and scaled, categorical columns are most-frequent imputed and one-hot encoded, all fitted on training data only.

### Python

```python
from ml_lab.datasets import Dataset

dataset = Dataset(
    X=X,                       # shape: (n_samples, n_features)
    y=y,                       # shape: (n_samples,)
    feature_names=["x1", "x2"],
    target_names=["class_a", "class_b"],
    task="classification",
    name="my_dataset",
)
```

For regression, `y` contains numbers, `target_names=None`, `task="regression"`.

## Tests

```bash
pytest
# or
ml-lab test
```

Tests cover, among other things:

- agreement with scikit-learn metrics (including ROC AUC);
- recovery of known linear coefficients, Ridge `alpha=0` vs OLS, Gradient Descent convergence;
- Logistic Regression, KNN, CART, XOR, Gaussian Naive Bayes, KMeans and MLP behaviour;
- PCA explained variance vs scikit-learn and inverse-transform roundtrip;
- K-fold coverage, stratified balance, repeated CV, grid search;
- imputers vs sklearn, one-hot encoding vs sklearn, pipelines and column transformers;
- schema validation errors and warnings;
- config loading, run directories, model save/load/predict;
- end-to-end classification, regression, clustering, benchmark and tabular experiments;
- scaler/softmax zero-division safety, shape and NaN errors.

## Limitations

- Scratch implementations are written for clarity and verification, not production performance.
- Decision Tree scratch uses greedy CART with a capped number of thresholds per feature; no pruning or feature subsampling.
- MLP scratch is one hidden layer, full-batch, sigmoid; it is not a replacement for PyTorch/JAX.
- KMeans assumes numeric features, spherical clusters and known k; the k-sweep is heuristic.
- `RidgeRegressionScratch` is closed-form L2, not regularized Gradient Descent.
- Repeated CV uses one fixed seed sequence; it reports variability across folds/repeats but is not a full nested-CV estimate.
- Pairwise Wilcoxon significance is underpowered with 3 datasets; add more datasets for stronger claims.
- Probability calibration (Brier score, reliability curves) is not implemented yet.
- EDA without a target is supported for CSV; training CLI experiments use bundled datasets or `ml-lab tabular`.
