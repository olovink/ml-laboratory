# ML Laboratory

A reproducible machine-learning laboratory. It includes:

- **Exploratory data analysis (EDA):** size, types, missing values, duplicates, statistics, target distributions, feature distributions, correlations;
- **algorithms implemented from scratch with NumPy** (models, preprocessing, statistics);
- **model training and tuning:** holdout evaluation, repeated stratified K-fold cross-validation with confidence intervals, grid search, **nested cross-validation**;
- **model comparison:** identical train/test splits and preprocessing within each experiment, a multi-dataset benchmark, **Friedman test**, **pairwise Wilcoxon with Holm correction**, **Nemenyi critical difference**;
- **pipelines for real tabular data:** missing-value imputation, one-hot encoding, schema validation, CSV training;
- **experiment tracking:** TOML configs, timestamped run directories, git commit and package versions, saved models and a `predict` command;
- **scikit-learn baselines** for independent checks;
- CSV/JSON results, PNG figures, Markdown reports and a static HTML site for **GitHub Pages**;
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
ml-lab eda --csv data/my_data.csv --target target --task classification

ml-lab classification --dataset iris
ml-lab regression --dataset diabetes
ml-lab clustering --dataset synthetic

ml-lab benchmark --datasets iris wine breast_cancer moons circles synthetic --cv 5 --repeats 3
ml-lab nested --dataset iris --task classification --outer-cv 5 --inner-cv 3

ml-lab tabular --csv examples/toy_classification.csv --target target --task classification

ml-lab runs
ml-lab predict --model <run>/models/classification_best.joblib --data examples/iris_sample.csv --output predictions.csv
ml-lab site --reports-dir <run>

ml-lab all
ml-lab test
```

Global parameters are passed before the command:

```bash
ml-lab --config configs/default.toml --reports-dir reports --random-state 42 --no-track all
```

Available classification datasets: `iris`, `wine`, `breast_cancer`, `digits`, `moons`, `circles`, `synthetic`.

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
datasets = ["iris", "wine", "breast_cancer", "moons", "circles", "synthetic"]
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
- `report.md` / `benchmark.md` / `eda_*.md` / `tabular_*.md` / `nested.md`;
- results in CSV and JSON;
- `figures/*.png`;
- `models/*.joblib` for the best model of each experiment.

`reports/latest_run.txt` points to the newest run. `ml-lab runs` prints all runs with their git hash and best models.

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
| Model selection | `KFold`, `StratifiedKFold`, `cross_validate`, `repeated_cross_validate`, `grid_search`, `nested_cross_validate` |
| Statistics | Student-t confidence intervals, Friedman test, pairwise Wilcoxon, Holm-Bonferroni, Nemenyi critical difference |

Public re-exports are available in `ml_lab.algorithms`.

### Metrics

- Classification: accuracy, precision, recall, F1 (`macro`, `micro`, `weighted`, `binary`), confusion matrix, classification report, ROC AUC (binary and one-vs-rest multiclass), ROC curves, **Brier score**, **expected calibration error (ECE)**, calibration curves.
- Regression: MAE, MSE, RMSE, R².
- Clustering: inertia, silhouette, adjusted Rand index.
- Scratch training saves `loss_history_` where applicable.

### Improved MLP and trees

- `MLPClassifierScratch`: ReLU/sigmoid hidden layer, Adam or SGD, mini-batch training, He/Xavier initialization, L2, early stopping on a validation split, deterministic seeds.
- Decision trees: Gini/entropy (classification) and squared/absolute error (regression), `max_features` (`sqrt`/`log2`/int), `min_impurity_decrease`, `random_state`, `feature_importances_`.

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
- **nested CV** (`ml-lab nested`) separates hyperparameter selection (inner CV) from performance estimation (outer CV);
- the benchmark ranks models per dataset and averages ranks (1 = best);
- the **Friedman test** checks whether at least one model differs overall;
- **pairwise two-sided Wilcoxon signed-rank tests** with **Holm correction** are shown in a significance heatmap (`*` = adjusted p < 0.05);
- the **Nemenyi post-hoc test** yields a critical difference and a critical-difference diagram.

Honest caveat: with 13 models and Holm correction, pairwise significance needs very strong evidence; the Nemenyi critical difference is also wide. The Friedman test and mean ranks remain the most reliable summary. More datasets improve the power of both tests.

## Experiments

### Classification

- train/test split 75% / 25%, `random_state=42`, stratified;
- repeated 5-fold stratified CV on the training set;
- scratch models + sklearn baselines: KNN, Logistic Regression, GaussianNB, Decision Tree, Random Forest, Gradient Boosting, SVM RBF, LDA;
- metrics: holdout accuracy / F1 / ROC AUC / Brier, CV F1 macro with CI, fit/predict time;
- selection by mean CV F1 macro (holdout F1 as fallback);
- confusion matrix, ROC curves, calibration curve and CV comparison figures;
- outputs include `classification_results.{csv,json}`, `models/classification_best.joblib`, `figures/classification_*.png`.

### Regression

- train/test split 75% / 25%, `random_state=42`;
- repeated 5-fold CV on the training set;
- scratch OLS, Ridge, Gradient Descent, KNN, Decision Tree + sklearn Linear Regression, Ridge, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR;
- metrics: holdout MAE/MSE/RMSE/R² and CV RMSE/R² with CI;
- selection by mean CV RMSE (holdout RMSE as fallback);
- outputs include `regression_results.{csv,json}`, `models/regression_best.joblib`, `figures/regression_*.png`.

### Clustering

- synthetic Gaussian blobs (or Iris);
- `StandardScaler`;
- `KMeansScratch` vs `sklearn.cluster.KMeans`;
- inertia, silhouette, adjusted Rand index;
- k-sweep over k=2..9 with inertia/silhouette plots and a suggested k;
- cluster visualization with `PCAScratch`;
- outputs include `clustering_k_sweep.csv`, `models/clustering_best.joblib`, `figures/clustering_*.png`.

### Multi-dataset benchmark

- every classification model on Iris, Wine, Breast Cancer, Moons, Circles and a synthetic dataset;
- repeated stratified CV with scaling inside each fold;
- per-dataset ranks averaged across datasets;
- Friedman test, pairwise Wilcoxon + Holm, Nemenyi CD, significance heatmap and CD diagram;
- outputs: `benchmark_results.{csv,json}`, `benchmark_ranking.csv`, `benchmark_significance.{csv,json}`, `benchmark.md`, `figures/benchmark_*.png`.

### Nested CV

```bash
ml-lab nested --dataset iris --task classification --outer-cv 5 --inner-cv 3
```

- inner grid search selects hyperparameters for KNN, Decision Tree and Logistic Regression (or Ridge, KNN and Tree for regression);
- outer folds give an unbiased score estimate with confidence intervals;
- selected parameters per fold are recorded (`nested_results.{csv,json}`, `nested.md`).

### Tabular CSV

```bash
ml-lab tabular --csv examples/toy_classification.csv --target target --task classification --imputation median
```

- schema validation and a warning profile;
- median/mean/iterative numeric imputation, most-frequent categorical imputation, one-hot encoding, scaling;
- all models, repeated CV with preprocessing fitted inside each fold;
- Markdown report, figures, saved best model.

### EDA

For bundled and CSV data: `eda_<name>.md`, `eda_<name>_profile.json` and `figures/eda_<name>_{distributions,correlation,target}.png`.

### Static site

```bash
ml-lab --reports-dir <run> site
```

Renders every Markdown report to HTML with copied figures (`<run>/site/index.html`). The `Pages` GitHub workflow runs `ml-lab all` and publishes the site on every push to `master`. Enable GitHub Pages with **Source: GitHub Actions** in the repository settings.

## Last `ml-lab all` run

Results from the last local run; exact numbers are regenerated in the run directory. `random_state=42` and fixed model seeds make the run deterministic. Runtime was about 104 seconds on this machine.

### Classification / Iris

Best by repeated CV F1 macro: **`sklearn LDA`** — holdout accuracy **1.000**, holdout F1 **1.000**, ROC AUC **1.000**, Brier **0.0025**, CV F1 **0.9697 ± 0.0202** (95% CI).

Best scratch model: **`KNNClassifierScratch`**, CV F1 **0.9641 ± 0.0184**.

### Regression / Diabetes

Best by repeated CV RMSE: **`RidgeRegressionScratch` (alpha=1)** — holdout RMSE **53.32**, R² **0.4859**, MAE **41.51**, CV RMSE **55.52 ± 2.10**.

### Clustering / synthetic blobs

`KMeansScratch` and sklearn KMeans both recovered the 4 clusters: adjusted Rand **1.000**, silhouette **0.8694**, inertia **7.516**; the k-sweep also suggests k=4.

### Multi-dataset benchmark

Friedman test: chi-square **20.90**, p **0.0518** (6 datasets × 13 models) — borderline evidence of an overall difference. Top mean rank: **`sklearn SVM RBF`** (rank **3.33**, mean F1 **0.9337**), then `MLP scratch 16 hidden` (rank **4.0**, mean F1 **0.9378**) and `sklearn Random Forest` (4.17). Nemenyi critical difference = **7.45**. No pairwise Wilcoxon test survived Holm correction.

### Nested CV / Iris

Outer 5-fold, inner 3-fold, mean F1 macro ± 95% CI:

| Model | Nested F1 | Most selected params |
|---|---|---|
| Logistic Regression scratch | **0.9598 ± 0.0348** | regularization=0.01 |
| KNN scratch | **0.9532 ± 0.0371** | k=5 |
| Decision Tree scratch | **0.9330 ± 0.0508** | max_depth=3, min_samples_leaf=3 |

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
  metrics.py             # metrics incl. ROC AUC, Brier, calibration
  model_selection.py     # KFold, StratifiedKFold, cross_validate, repeated, grid_search, nested
  naive_bayes.py         # Gaussian Naive Bayes
  neural_network.py      # MLP from scratch
  pipeline.py            # Pipeline, ColumnTransformerScratch
  plotting.py            # comparison/confusion/ROC/calibration/regression/clustering/benchmark/significance/CD plots
  preprocessing.py       # scaler, shape checks, softmax/sigmoid
  reporting.py           # Markdown report rendering
  schema.py              # tabular data validation
  site.py                # Markdown -> static HTML site
  stat_tools.py          # confidence intervals, Friedman, Wilcoxon, Holm, Nemenyi
  tabular.py             # preprocessing builder for mixed CSV data
  tracking.py            # run directories, environment capture, model save/load/predict
  tree.py                # CART decision trees
  experiments/
    benchmark.py
    classification.py
    clustering.py
    core.py              # shared holdout + repeated CV evaluation
    eda_experiment.py
    nested.py            # nested CV command
    regression.py
    tabular.py
  cli.py

configs/                  # default.toml, quick.toml
examples/                 # sample CSVs
tests/                    # unit + integration-style tests
reports/                  # generated artifacts (git-ignored)
data/                     # local CSV/datasets
.github/workflows/ci.yml  # lint + tests on GitHub Actions
.github/workflows/pages.yml # build reports and deploy to GitHub Pages
LICENSE                   # MIT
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

- agreement with scikit-learn metrics (ROC AUC, Brier, calibration curve);
- recovery of known linear coefficients, Ridge `alpha=0` vs OLS, Gradient Descent convergence;
- Logistic Regression, KNN, CART (Gini/entropy, median leaves, feature importances), XOR, Gaussian Naive Bayes, KMeans;
- MLP variants (ReLU/sigmoid, Adam/SGD, mini-batch, early stopping, determinism);
- PCA explained variance vs scikit-learn and inverse-transform roundtrip;
- K-fold coverage, stratified balance, repeated CV, grid search, nested CV;
- imputers vs sklearn, one-hot encoding vs sklearn, pipelines and column transformers;
- schema validation errors and warnings;
- config loading, run directories, model save/load/predict;
- Friedman, Wilcoxon, Holm and Nemenyi statistics;
- end-to-end classification, regression, clustering, benchmark, tabular and site generation;
- scaler/softmax zero-division safety, shape and NaN errors.

## Limitations

- Scratch implementations are written for clarity and verification, not production performance.
- Decision Tree scratch uses greedy CART with a capped number of thresholds per feature; no pruning.
- MLP scratch is one hidden layer; it is not a replacement for PyTorch/JAX.
- KMeans assumes numeric features, spherical clusters and known k; the k-sweep is heuristic.
- `RidgeRegressionScratch` is closed-form L2, not regularized Gradient Descent.
- Repeated CV uses one fixed seed sequence; nested CV is available but not part of `all`.
- Pairwise Wilcoxon and Nemenyi are conservative with 13 models; more datasets are needed for sharper conclusions.
- EDA without a target is supported for CSV; training CLI experiments use bundled datasets or `ml-lab tabular`.

## License

MIT. See [LICENSE](LICENSE).
