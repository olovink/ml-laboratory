# ML Laboratory

A reproducible machine-learning laboratory. It includes:

- **Exploratory data analysis (EDA):** size, types, missing values, duplicates, statistics, target distributions, feature distributions, correlations;
- **algorithms implemented from scratch with NumPy;**
- **model training and tuning:** holdout evaluation, stratified K-fold cross-validation, grid search;
- **model comparison** on identical train/test splits and identical preprocessing within each experiment, plus a multi-dataset benchmark;
- **scikit-learn baselines** for independent checks;
- CSV/JSON results, PNG figures, Markdown reports;
- unit and integration tests for formulas, metrics, convergence, and algorithm correctness;
- a GitHub Actions CI workflow that lints and tests on every push.

## Quick start

```bash
python -m pip install -e '.[dev]'
ml-lab all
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

Artifacts are saved to `reports/`. The main report is `reports/report.md`.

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

ml-lab benchmark --datasets iris wine breast_cancer --cv 5

ml-lab all
ml-lab test
```

Global parameters are passed before the command:

```bash
ml-lab --reports-dir reports --random-state 42 all
```

For CSV regression targets, use `--task regression`.

## Algorithms implemented from scratch

| Area | Implementations |
|---|---|
| Linear regression | `LinearRegressionScratch`, `LinearRegressionGDScratch`, `RidgeRegressionScratch` |
| Classification | `LogisticRegressionScratch`, `KNNClassifierScratch`, `GaussianNBScratch`, `DecisionTreeClassifierScratch`, `MLPClassifierScratch` |
| Regression | `KNNRegressorScratch`, `DecisionTreeRegressorScratch` |
| Clustering | `KMeansScratch` with k-means++, repeated restarts, empty-cluster handling |
| Dimensionality reduction | `PCAScratch` via SVD with explained variance ratios |
| Neural network | one-hidden-layer MLP: sigmoid hidden layer + softmax output + cross-entropy + L2 + backpropagation |
| Model selection | `KFold`, `StratifiedKFold`, `cross_validate`, `grid_search` |

Public re-exports are available in `ml_lab.algorithms`.

### Metrics

- Classification: accuracy, precision, recall, F1 (`macro`, `micro`, `weighted`, `binary`), confusion matrix, classification report, ROC AUC (binary and one-vs-rest multiclass), ROC curves.
- Regression: MAE, MSE, RMSE, R².
- Clustering: inertia, silhouette, adjusted Rand index.
- Scratch training saves `loss_history_` where applicable.

### Preprocessing

- `StandardScaler`, fitted **only on training data** (and inside each CV fold);
- train/test split;
- intercept handling;
- numeric feature checks;
- synthetic datasets and bundled scikit-learn datasets.

## Experiments

### Classification: Iris

- train/test split: 75% / 25%;
- `random_state=42`;
- `stratify=y`;
- feature scaling;
- 5-fold stratified cross-validation on the training set for every model;
- scratch models + sklearn baselines: KNN, Logistic Regression, GaussianNB, Decision Tree, Random Forest, Gradient Boosting, SVM RBF, LDA;
- metrics: holdout accuracy / F1 / ROC AUC, CV F1 macro (mean ± std), fit/predict time;
- best model selected by CV F1 macro (holdout F1 as fallback);
- confusion matrix and ROC curves for the best model;
- outputs:
  - `reports/classification_results.csv`
  - `reports/classification_results.json`
  - `reports/classification_best_model.json`
  - `reports/classification_report_best.json`
  - `reports/classification_confusion_matrix.csv`
  - `reports/figures/classification_*.png`

### Regression: Diabetes

- train/test split: 75% / 25%;
- `random_state=42`;
- feature scaling; target is not scaled;
- 5-fold cross-validation on the training set;
- scratch OLS, Ridge, Gradient Descent, KNN, Decision Tree + sklearn Linear Regression, Ridge, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR;
- metrics: holdout MAE, MSE, RMSE, R² and CV RMSE (mean ± std), fit/predict time;
- best model selected by CV RMSE (holdout RMSE as fallback);
- predictions-vs-actual and residual plots;
- outputs:
  - `reports/regression_results.csv`
  - `reports/regression_results.json`
  - `reports/regression_best_model.json`
  - `reports/figures/regression_*.png`

### Clustering

- synthetic Gaussian blobs (or Iris);
- `StandardScaler`;
- `KMeansScratch` vs `sklearn.cluster.KMeans`;
- inertia, silhouette, adjusted Rand index;
- k-sweep over k=2..9 with inertia/silhouette plots and a silhouette-based suggested k;
- cluster visualization through `PCAScratch` when there are more than two features;
- outputs:
  - `reports/clustering_results.csv`
  - `reports/clustering_results.json`
  - `reports/clustering_best_model.json`
  - `reports/clustering_k_sweep.csv`
  - `reports/figures/clustering_*.png`

### Benchmark across datasets

- every classification model evaluated on Iris, Wine and Breast Cancer;
- stratified 5-fold CV with scaling inside each fold;
- per-dataset ranks averaged across datasets;
- outputs:
  - `reports/benchmark_results.csv`
  - `reports/benchmark_ranking.csv`
  - `reports/benchmark_results.json`
  - `reports/benchmark.md`
  - `reports/figures/benchmark_f1_heatmap.png`

### EDA

For bundled and CSV data, the lab creates:

- `reports/eda_<name>.md`
- `reports/eda_<name>_profile.json`
- `reports/figures/eda_<name>_distributions.png`
- `reports/figures/eda_<name>_correlation.png`
- `reports/figures/eda_<name>_target.png`

## Last `ml-lab all` run

The following are actual results from the last local run in this repository. The full generated table is in `reports/report.md`. Numbers can change slightly after changes; `random_state=42` makes experiments reproducible. Runtime depends on the machine (about 37 seconds locally).

### Classification / Iris

Best by CV F1 macro: **`sklearn LDA`**, holdout accuracy = **1.000**, holdout F1 macro = **1.000**, ROC AUC = **1.000**, CV F1 macro = **0.9738 ± 0.0340**.

Best scratch model in this run: **`Logistic Regression scratch`**, holdout F1 macro = **0.9487**, CV F1 macro = **0.9654 ± 0.0316**.

### Regression / Diabetes

Best by CV RMSE: **`Ridge scratch alpha=1`**, holdout RMSE = **53.32**, R² = **0.4859**, MAE = **41.51**, CV RMSE = **55.55 ± 3.20**.

Closed-form scratch OLS holdout RMSE = **53.37**, R² = **0.4849**; scratch Ridge improves slightly over scratch OLS on this holdout.

### Clustering / synthetic blobs

Both **`KMeansScratch`** and sklearn KMeans recovered the 4 clusters: adjusted Rand = **1.000**, silhouette ≈ **0.8694**, inertia ≈ **7.516**. The k-sweep also suggests k=4 by silhouette. `KMeansScratch` is listed first among equal-silhouette results in the generated table.

### Multi-dataset benchmark

Top model by mean rank across Iris, Wine and Breast Cancer: **`MLP scratch 16 hidden`** (mean rank **2.33**, mean F1 macro **0.9697**), followed closely by `Logistic Regression scratch` (2.33 / 0.9695) and `sklearn Logistic Regression` (2.33 / 0.9678).

## Structure

```text
src/ml_lab/
  algorithms.py          # re-exports scratch algorithms
  base.py                # estimator base classes
  clustering.py          # KMeansScratch
  datasets.py            # synthetic + sklearn datasets, Dataset
  decomposition.py       # PCAScratch
  eda.py                 # profiling + plots + markdown
  knn.py                 # KNN classifier/regressor
  linear_model.py        # linear + logistic regression
  metrics.py             # metrics incl. ROC AUC / ROC curves
  model_selection.py     # KFold, StratifiedKFold, cross_validate, grid_search
  naive_bayes.py         # Gaussian Naive Bayes
  neural_network.py      # MLP from scratch
  plotting.py            # comparison/confusion/ROC/regression/clustering/benchmark plots
  preprocessing.py       # scaler, shape checks, softmax/sigmoid
  tree.py                # CART decision trees
  experiments/
    benchmark.py
    classification.py
    clustering.py
    eda_experiment.py
    regression.py
  cli.py
  reporting.py

tests/                    # unit + integration-style tests
reports/                  # generated artifacts
data/                     # local CSV/datasets
.github/workflows/ci.yml  # lint + tests on GitHub Actions
```

## Add your own algorithm

1. Implement `fit` / `predict`; add `predict_proba` for probabilistic classification.
2. Inherit from `BaseClassifier` or `BaseRegressor` if useful.
3. Test it on a simple example where the answer is known in advance.
4. Add it to `build_classification_models`, `build_regression_models`, or the clustering experiment.
5. Reuse `X_train_s`, `X_test_s`, `y_train`, `y_test`, scaler, and metrics.
6. Add tests. Do not modify test data just to make a check pass; fix the underlying error.

## Add your own dataset

### CSV

```bash
ml-lab eda --csv data/my_data.csv --target target --task classification
```

Regression:

```bash
ml-lab eda --csv data/my_data.csv --target target --task regression
```

CSV EDA expects numeric features. Remove or encode non-numeric columns before training. Missing numeric values in CSV EDA are counted first and then filled with zeros; honest training needs a separate imputer fitted only on training data.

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
- recovery of known linear coefficients;
- Ridge `alpha=0` vs OLS;
- Gradient Descent convergence;
- Logistic Regression on Iris;
- KNN, CART, XOR, Gaussian Naive Bayes;
- KMeans on two known blobs;
- MLP loss reduction + accuracy;
- PCA explained variance vs scikit-learn and inverse-transform roundtrip;
- K-fold coverage, stratified balance, cross-validation and grid search;
- EDA and artifact generation;
- end-to-end classification, regression, clustering and benchmark experiments;
- scaler/softmax zero-division safety;
- shape and NaN errors.

## Limitations

- Scratch implementations are written for clarity and verification, not production performance.
- Decision Tree scratch uses greedy CART with a capped number of thresholds per feature; no pruning or feature subsampling.
- MLP scratch is one hidden layer, full-batch, sigmoid; it is not a replacement for PyTorch/JAX.
- KMeans assumes numeric features, spherical clusters, and known k; the k-sweep is only a heuristic.
- `RidgeRegressionScratch` is closed-form L2, not regularized Gradient Descent.
- Experiments use one holdout plus single-run K-fold CV; statistically stronger conclusions need repeated CV with different seeds.
- EDA without a target is supported for CSV; training CLI experiments currently use bundled numeric datasets.
