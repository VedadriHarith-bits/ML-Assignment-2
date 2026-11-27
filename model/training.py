"""Training and evaluation helpers for the Adult income classification assignment."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
POSITIVE_CLASS = ">50K"
METRIC_COLUMNS = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a train-only preprocessing transformer for numeric and categorical data."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # dense output is required by GaussianNB; the Adult data is small enough for it.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # compatibility with scikit-learn versions before 1.2
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_models(preprocessor: ColumnTransformer) -> Dict[str, Pipeline]:
    """Create the five required classifiers with identical preprocessing logic."""
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE, min_samples_leaf=2
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
            min_samples_leaf=2,
        ),
    }

    # Each model gets its own unfitted preprocessing object. This avoids sharing
    # a mutable fitted transformer between otherwise independent pipelines.
    return {
        name: Pipeline(
            steps=[("preprocessor", clone(preprocessor)), ("classifier", estimator)]
        )
        for name, estimator in estimators.items()
    }


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calculate all six assignment metrics; >50K is treated as the positive class."""
    predictions = model.predict(X_test)
    classifier = model.named_steps["classifier"]
    class_labels = list(classifier.classes_)
    if POSITIVE_CLASS not in class_labels:
        raise ValueError(f"Expected positive class {POSITIVE_CLASS!r}; found {class_labels}")
    positive_index = class_labels.index(POSITIVE_CLASS)
    positive_probabilities = model.predict_proba(X_test)[:, positive_index]
    y_test_binary = (y_test == POSITIVE_CLASS).astype(int)

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "AUC": roc_auc_score(y_test_binary, positive_probabilities),
        "Precision": precision_score(
            y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0
        ),
        "F1": f1_score(y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0),
        "MCC": matthews_corrcoef(y_test, predictions),
    }


def train_evaluate_save(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    project_dir: Path,
) -> pd.DataFrame:
    """Fit models using training data only, evaluate on held-out test data and save artifacts."""
    model_dir = project_dir / "model"
    results_dir = project_dir / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    base_preprocessor = make_preprocessor(X_train)
    models = build_models(base_preprocessor)
    rows = []
    fitted_models = {}

    for model_name, pipeline in models.items():
        print(f"\nTraining {model_name} ...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        rows.append({"Model": model_name, **metrics})
        fitted_models[model_name] = pipeline
        safe_name = model_name.lower().replace(" ", "_").replace("-", "")
        joblib.dump(pipeline, model_dir / f"{safe_name}.joblib", compress=3)
        print("  " + " | ".join(f"{key}: {value:.4f}" for key, value in metrics.items()))

    results = pd.DataFrame(rows)
    results.to_csv(results_dir / "model_metrics.csv", index=False)
    plot_metric_comparison(results, results_dir / "model_metric_comparison.png")
    plot_confusion_matrices(fitted_models, X_test, y_test, results_dir / "confusion_matrices.png")
    return results


def plot_metric_comparison(results: pd.DataFrame, output_path: Path) -> None:
    """Plot all six required metrics for each of the five models."""
    plot_data = results.melt(
        id_vars="Model", value_vars=METRIC_COLUMNS,
        var_name="Metric", value_name="Score"
    )
    plt.figure(figsize=(14, 7))
    sns.barplot(data=plot_data, x="Metric", y="Score", hue="Model")
    plt.ylim(-1.0, 1.05)
    plt.title("Classification Model Comparison - Six Evaluation Metrics")
    plt.xlabel("Evaluation metric")
    plt.ylabel("Score")
    plt.legend(title="ML model", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(
    models: Dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series,
    output_path: Path
) -> None:
    """Create a side-by-side confusion-matrix visualization for all classifiers."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    labels = ["<=50K", ">50K"]
    for ax, (name, model) in zip(axes, models.items()):
        predictions = model.predict(X_test)
        matrix = confusion_matrix(y_test, predictions, labels=labels)
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=labels, yticklabels=labels, ax=ax
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
    axes[-1].axis("off")
    fig.suptitle("Confusion Matrices on the 20% Test Set", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
