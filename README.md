# ML Laboratory

A reproducible machine-learning laboratory. It includes:

- **Exploratory data analysis (EDA):** size, types, missing values, duplicates, statistics, target distributions, feature distributions, correlations;
- **algorithms implemented from scratch with NumPy;**
- **model training;**
- **model comparison** on identical train/test splits and identical preprocessing within each experiment;
- **scikit-learn baselines** for independent checks;
- CSV/JSON results, PNG figures, Markdown reports;
- unit tests for formulas, metrics, convergence, and algorithm correctness.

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
| Neural network | one-hidden-layer MLP: sigmoid hidden layer + softmax output + cross-entropy + L2 + backpropagation |

Public re-exports are available in `ml_lab.algorithms`.

### Metrics

- Classification: accuracy, precision, recall, F1 (`macro`, `micro`, `weighted`, `binary`), confusion matrix, classification report.
- Regression: MAE, MSE, RMSE, R².
- Clustering: inertia, silhouette, adjusted Rand index.
- Scratch training saves `loss_history_` where applicable.

### Preprocessing

- `StandardScaler`, fitted **only on training data**;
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
- scratch models + sklearn baselines: KNN, Logistic Regression, GaussianNB, Decision Tree, Random Forest, Gradient Boosting, SVM RBF, LDA;
- metrics: accuracy, macro precision, macro recall, macro F1, fit/predict time;
- confusion matrix for the best model by macro F1;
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
- scratch OLS, Ridge, Gradient Descent, KNN, Decision Tree + sklearn Linear Regression, Ridge, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR;
- metrics: MAE, MSE, RMSE, R², fit/predict time;
- best model by RMSE;
- predictions-vs-actual and residual plots;
- outputs:
  - `reports/regression_results.csv`
  - `reports/regression_results.json`
  - `reports/regression_best_model.json`
  - `reports/figures/regression_*.png`

### Clustering

- synthetic Gaussian blobs;
- k=4;
- `StandardScaler`;
- `KMeansScratch` vs `sklearn.cluster.KMeans`;
- inertia, silhouette, adjusted Rand index;
- cluster visualization through PCA when there are more than two features;
- outputs:
  - `reports/clustering_results.csv`
  - `reports/clustering_results.json`
  - `reports/clustering_best_model.json`
  - `reports/figures/clustering_*.png`

### EDA

For bundled and CSV data, the lab creates:

- `reports/eda_<name>.md`
- `reports/eda_<name>_profile.json`
- `reports/figures/eda_<name>_distributions.png`
- `reports/figures/eda_<name>_correlation.png`
- `reports/figures/eda_<name>_target.png`

## Last `ml-lab all` run

The following are actual results from the last local run in this repository. The full generated table is in `reports/report.md`. Numbers can change slightly after changes; `random_state=42` makes experiments reproducible. Runtime depends on the machine.

### Classification / Iris

Best by macro F1: **`sklearn LDA`**, accuracy = **1.000**, F1 macro = **1.000**.

Best scratch model in this run: **`Logistic Regression scratch`**, accuracy = **0.9474**, F1 macro = **0.9487**.

### Regression / Diabetes

Best by RMSE: **`Ridge scratch alpha=1`**, RMSE = **53.32**, R² = **0.4859**, MAE = **41.51**.

Closed-form scratch OLS RMSE = **53.37**, R² = **0.4849**; scratch Ridge improves slightly over scratch OLS on this holdout.

### Clustering / synthetic blobs

Both **`KMeansScratch`** and sklearn KMeans recovered the 4 clusters: adjusted Rand = **1.000**, silhouette ≈ **0.8694**, inertia ≈ **7.516**. `KMeansScratch` is listed first among equal-silhouette results in the generated table.

## Structure

```text
src/ml_lab/
  algorithms.py          # re-exports scratch algorithms
  base.py                # estimator base classes
  clustering.py          # KMeansScratch
  datasets.py            # synthetic + sklearn datasets, Dataset
  eda.py                 # profiling + plots + markdown
  knn.py                 # KNN classifier/regressor
  linear_model.py        # linear + logistic regression
  metrics.py             # metrics
  naive_bayes.py         # Gaussian Naive Bayes
  neural_network.py      # MLP from scratch
  plotting.py            # comparison/confusion/regression/clustering plots
  preprocessing.py       # scaler, shape checks, softmax/sigmoid
  tree.py                # CART decision trees
  experiments/
    classification.py
    clustering.py
    eda_experiment.py
    regression.py
  cli.py
  reporting.py

tests/                    # unit + integration-style tests
reports/                  # generated artifacts
data/                     # local CSV/datasets
```

## Add your own algorithm

1. Implement `fit` / `predict`; add `predict_proba` for probabilistic classification.
2. Inherit from `BaseClassifier` or `BaseRegressor` if useful.
3. Test it on a simple example where the answer is known in advance.
4. Add it to `models` in `experiments/classification.py`, `experiments/regression.py`, or `experiments/clustering.py`.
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

- agreement with scikit-learn metrics;
- recovery of known linear coefficients;
- Ridge `alpha=0` vs OLS;
- Gradient Descent convergence;
- Logistic Regression on Iris;
- KNN, CART, XOR, Gaussian Naive Bayes;
- KMeans on two known blobs;
- MLP loss reduction + accuracy;
- EDA and artifact generation;
- scaler/softmax zero-division safety;
- shape and NaN errors.

## Limitations

- Scratch implementations are written for clarity and verification, not production performance.
- Decision Tree scratch uses greedy CART with a capped number of thresholds per feature; no pruning or feature subsampling.
- MLP scratch is one hidden layer, full-batch, sigmoid; it is not a replacement for PyTorch/JAX.
- KMeans assumes numeric features, spherical clusters, and known k.
- `RidgeRegressionScratch` is closed-form L2, not regularized Gradient Descent.
- Experiments compare quality on one holdout; statistically stronger conclusions need cross-validation and repeated runs.
- EDA without a target is supported for CSV; training CLI experiments currently use bundled numeric datasets.
