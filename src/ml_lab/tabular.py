from __future__ import annotations

from .encode import OneHotEncoderScratch
from .impute import IterativeImputerScratch, SimpleImputerScratch
from .pipeline import ColumnTransformerScratch, Pipeline
from .preprocessing import StandardScaler

IMPUTATION_STRATEGIES = {"median", "mean", "iterative"}


def build_tabular_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    imputation: str = "median",
    scale_numeric: bool = True,
) -> ColumnTransformerScratch:
    """Preprocessing for mixed tabular data: impute, encode, scale.

    Categorical columns are most-frequent imputed and one-hot encoded
    (first category dropped). Numeric columns are imputed with the chosen
    strategy and optionally standardized.
    """
    if imputation not in IMPUTATION_STRATEGIES:
        raise ValueError(
            f"Unknown imputation={imputation}. Available: {sorted(IMPUTATION_STRATEGIES)}"
        )
    transformers: list[tuple[str, object, list[str]]] = []
    if numeric_columns:
        numeric_steps: list[tuple[str, object]] = []
        if imputation == "iterative":
            numeric_steps.append(("imputer", IterativeImputerScratch()))
        else:
            numeric_steps.append(("imputer", SimpleImputerScratch(strategy=imputation)))
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), list(numeric_columns)))
    if categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputerScratch(strategy="most_frequent")),
                        ("onehot", OneHotEncoderScratch(drop_first=True)),
                    ]
                ),
                list(categorical_columns),
            )
        )
    if not transformers:
        raise ValueError("No numeric or categorical columns to preprocess")
    return ColumnTransformerScratch(transformers, remainder="drop")
