"""Run the complete Adult income classification assignment.

Default: download dataset 2 from the UCI Machine Learning Repository.
Offline alternative: pass --csv-path pointing to a headered CSV containing all
14 predictor columns and the income target column.
"""
from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from model.training import RANDOM_STATE, POSITIVE_CLASS, train_evaluate_save

PROJECT_DIR = Path(__file__).resolve().parent
TARGET_NAME = "income"


ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", TARGET_NAME,
]


def load_local_adult_archive(archive_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and combine UCI's original adult.data and labelled adult.test files."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Adult dataset archive not found: {archive_path}")

    with ZipFile(archive_path) as archive:
        members = {Path(name).name.lower(): name for name in archive.namelist()}
        required = {"adult.data", "adult.test"}
        if not required.issubset(members):
            raise ValueError(
                "The dataset ZIP must contain adult.data and adult.test. "
                f"Found: {sorted(members)}"
            )
        train_frame = pd.read_csv(
            BytesIO(archive.read(members["adult.data"])),
            header=None, names=ADULT_COLUMNS, skipinitialspace=True,
            na_values=["?"], skip_blank_lines=True,
        )
        # The official adult.test file starts with a descriptive comment line.
        test_frame = pd.read_csv(
            BytesIO(archive.read(members["adult.test"])),
            header=None, names=ADULT_COLUMNS, skiprows=1, skipinitialspace=True,
            na_values=["?"], skip_blank_lines=True,
        )

    combined = pd.concat([train_frame, test_frame], ignore_index=True)
    X = combined.drop(columns=[TARGET_NAME])
    y = combined[TARGET_NAME].copy()
    y.name = TARGET_NAME
    print(
        f"Loaded {len(train_frame):,} rows from adult.data and "
        f"{len(test_frame):,} rows from adult.test."
    )
    return X, y


def load_uci_adult() -> tuple[pd.DataFrame, pd.Series]:
    """Download the Adult dataset as a fallback when no local archive is present."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise RuntimeError(
            "No local data/adult.zip found and ucimlrepo is not installed. "
            "Restore data/adult.zip or install requirements."
        ) from exc

    dataset = fetch_ucirepo(id=2)
    X = dataset.data.features.copy()
    targets = dataset.data.targets
    if targets is None or targets.empty:
        raise ValueError("The UCI response did not contain a target column.")
    y = targets.iloc[:, 0].copy()
    y.name = TARGET_NAME
    return X, y


def load_csv_dataset(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load a user-downloaded, headered CSV; income/class/target or final column is target."""
    frame = pd.read_csv(csv_path)
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
    possible_targets = [TARGET_NAME, "class", "target", "label"]
    target_column = next(
        (column for column in possible_targets if column in frame.columns),
        frame.columns[-1],
    )
    y = frame.pop(target_column)
    y.name = TARGET_NAME
    return frame, y


def clean_raw_data(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Normalize strings and missing markers, remove duplicate rows and missing targets."""
    X = X.copy()
    y = y.copy()
    X.columns = [str(column).strip().lower().replace(" ", "_") for column in X.columns]

    for column in X.select_dtypes(include=["object", "string"]).columns:
        X[column] = X[column].map(lambda value: value.strip() if isinstance(value, str) else value)
    X = X.replace({"?": np.nan, "": np.nan})

    y = y.astype("string").str.strip().str.replace(r"\.$", "", regex=True)
    y = y.replace({"?": pd.NA, "": pd.NA})
    frame = X.copy()
    frame[TARGET_NAME] = y

    rows_before = len(frame)
    missing_target_rows = int(frame[TARGET_NAME].isna().sum())
    frame = frame.dropna(subset=[TARGET_NAME])
    duplicate_rows = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)

    y_clean = frame.pop(TARGET_NAME).astype(str)
    X_clean = frame
    if set(y_clean.unique()) != {"<=50K", ">50K"}:
        raise ValueError(
            "Expected Adult income labels '<=50K' and '>50K'. "
            f"Found: {sorted(y_clean.unique().tolist())}"
        )

    report = {
        "rows_before_cleaning": rows_before,
        "missing_target_rows_removed": missing_target_rows,
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_cleaning": len(X_clean),
        "predictor_count": X_clean.shape[1],
        "missing_values_by_feature": X_clean.isna().sum().astype(int).to_dict(),
        "numeric_features": X_clean.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_features": X_clean.select_dtypes(exclude=[np.number]).columns.tolist(),
    }
    return X_clean, y_clean, report


def save_dataset_profile(
    X: pd.DataFrame, y: pd.Series, profile: dict, results_dir: Path
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    missing = pd.Series(profile["missing_values_by_feature"], name="Missing values")
    missing.to_csv(results_dir / "missing_values_by_feature.csv", header=True)

    class_counts = y.value_counts().reindex(["<=50K", ">50K"], fill_value=0)
    class_frame = class_counts.rename_axis("Income class").reset_index(name="Count")
    class_frame["Percentage"] = class_frame["Count"] / class_frame["Count"].sum() * 100
    class_frame.to_csv(results_dir / "class_distribution.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.bar(class_frame["Income class"], class_frame["Count"])
    plt.title("Target Class Distribution Before Train-Test Split")
    plt.xlabel("Annual income class")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(results_dir / "class_distribution.png", dpi=220, bbox_inches="tight")
    plt.close()

    profile_to_save = {
        key: value for key, value in profile.items()
        if key != "missing_values_by_feature"
    }
    profile_to_save["total_missing_feature_values"] = int(X.isna().sum().sum())
    profile_to_save["class_distribution"] = {
        str(index): int(value) for index, value in class_counts.items()
    }
    profile_to_save["numeric_features"] = profile["numeric_features"]
    profile_to_save["categorical_features"] = profile["categorical_features"]
    with open(results_dir / "dataset_profile.json", "w", encoding="utf-8") as file:
        json.dump(profile_to_save, file, indent=2)


def make_observations(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Generate short, metric-grounded observations without inventing explanations."""
    ordered = results.sort_values(
        by=["F1", "AUC", "MCC"], ascending=False
    ).reset_index(drop=True)
    winner = ordered.iloc[0]
    observations = []
    for _, row in results.iterrows():
        if row["Precision"] == 0 and row["Recall"] == 0:
            behaviour = "the model did not correctly identify any >50K cases at the default classification threshold."
        elif row["Precision"] > row["Recall"] + 0.05:
            behaviour = "precision is higher than recall, so the model is more selective when predicting the >50K class."
        elif row["Recall"] > row["Precision"] + 0.05:
            behaviour = "recall is higher than precision, so it identifies more >50K cases but also makes more false-positive predictions."
        else:
            behaviour = "precision and recall are relatively close, indicating a more balanced positive-class trade-off."
        observations.append({
            "Model": row["Model"],
            "Observation": (
                f"Accuracy={row['Accuracy']:.3f}, AUC={row['AUC']:.3f}, "
                f"F1={row['F1']:.3f}, MCC={row['MCC']:.3f}; {behaviour}"
            ),
        })
    winner_text = (
        f"{winner['Model']} is the overall winner under the stated selection rule "
        f"(highest F1; ties are broken by AUC and then MCC). Its F1 is "
        f"{winner['F1']:.3f}, AUC is {winner['AUC']:.3f}, and MCC is {winner['MCC']:.3f}."
    )
    return pd.DataFrame(observations), winner_text


def update_readme(
    results: pd.DataFrame,
    observations: pd.DataFrame,
    winner: str,
    X: pd.DataFrame,
    y: pd.Series,
    profile: dict,
) -> None:
    readme_path = PROJECT_DIR / "README.md"
    if not readme_path.exists():
        return
    start_marker = "<!-- RESULTS:START -->"
    end_marker = "<!-- RESULTS:END -->"
    content = readme_path.read_text(encoding="utf-8")
    start = content.find(start_marker)
    end = content.find(end_marker)
    if start < 0 or end < 0 or end <= start:
        print("README result markers not found; metrics are still saved in results/.")
        return

    table_lines = [
        "| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        table_lines.append(
            f"| {row['Model']} | {row['Accuracy']:.4f} | {row['AUC']:.4f} | "
            f"{row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1']:.4f} | {row['MCC']:.4f} |"
        )

    observation_lines = [
        "| ML Model Name | Observation about model performance |",
        "|---|---|",
    ]
    for _, row in observations.iterrows():
        observation_lines.append(f"| {row['Model']} | {row['Observation']} |")
    observation_lines.append(f"| **Overall Winner** | {winner} |")

    class_counts = y.value_counts().reindex(["<=50K", ">50K"], fill_value=0)
    total_records = int(class_counts.sum())
    class_distribution_lines = [
        "| Income class | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for income_class, count in class_counts.items():
        percentage = (int(count) / total_records * 100) if total_records else 0.0
        class_distribution_lines.append(
            f"| {income_class} | {int(count)} | {percentage:.2f}% |"
        )

    dataset_summary_lines = [
        "### Dataset profile after cleaning",
        "",
        f"- Records retained: **{len(X):,}**",
        f"- Predictor features: **{X.shape[1]}** "
        f"({len(profile['numeric_features'])} numeric and {len(profile['categorical_features'])} categorical)",
        f"- Missing target rows removed: **{profile['missing_target_rows_removed']:,}**",
        f"- Exact duplicate rows removed: **{profile['duplicate_rows_removed']:,}**",
        f"- Missing predictor values before imputation: **{int(X.isna().sum().sum()):,}**",
        "",
        "### Class distribution before train-test split",
        "",
        *class_distribution_lines,
    ]

    generated = (
        start_marker + "\n\n" + "\n".join(dataset_summary_lines)
        + "\n\n### Evaluation metrics\n\n" + "\n".join(table_lines)
        + "\n\n### Model observations\n\n" + "\n".join(observation_lines)
        + "\n\n### Metric comparison graph\n\n"
        + "![Comparison of all six evaluation metrics for the five classifiers](results/model_metric_comparison.png)\n\n"
        + "### Confusion matrices\n\n"
        + "![Confusion matrices for the five classifiers](results/confusion_matrices.png)\n\n"
        + "### Class distribution\n\n"
        + "![Distribution of the two income classes](results/class_distribution.png)\n\n"
        + end_marker
    )
    content = content[:start] + generated + content[end + len(end_marker):]
    readme_path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the five-model Adult income classification assignment")
    parser.add_argument(
        "--csv-path", type=Path, default=None,
        help="Optional headered CSV with predictor columns and an income target column."
    )
    parser.add_argument(
        "--data-zip", type=Path, default=PROJECT_DIR / "data" / "adult.zip",
        help="UCI source ZIP containing adult.data and adult.test (default: data/adult.zip)."
    )
    args = parser.parse_args()

    print("Loading the UCI Adult (Census Income) dataset ...")
    if args.csv_path:
        X_raw, y_raw = load_csv_dataset(args.csv_path)
    elif args.data_zip.exists():
        X_raw, y_raw = load_local_adult_archive(args.data_zip)
    else:
        print("Local archive not found; attempting the UCI online repository ...")
        X_raw, y_raw = load_uci_adult()

    X, y, profile = clean_raw_data(X_raw, y_raw)
    if len(X) < 1000 or X.shape[1] < 12:
        raise ValueError(
            f"Assignment dataset requirement not met: {len(X)} rows and {X.shape[1]} features. "
            "Need at least 1,000 rows and 12 predictor features."
        )

    results_dir = PROJECT_DIR / "results"
    save_dataset_profile(X, y, profile, results_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # The held-out test CSV is required by the assignment. It is exported with labels
    # only after the split; the model pipeline never fits on this file.
    test_data = X_test.copy()
    test_data[TARGET_NAME] = y_test.values
    test_data.to_csv(PROJECT_DIR / "test_data.csv", index=False)

    split_summary = {
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_class_distribution": y_train.value_counts(normalize=True).mul(100).round(2).to_dict(),
        "test_class_distribution": y_test.value_counts(normalize=True).mul(100).round(2).to_dict(),
    }
    with open(results_dir / "split_summary.json", "w", encoding="utf-8") as file:
        json.dump(split_summary, file, indent=2)

    print(f"Dataset after cleaning: {len(X):,} rows x {X.shape[1]} features")
    print(f"Numeric features: {len(profile['numeric_features'])}; categorical features: {len(profile['categorical_features'])}")
    print(f"Missing feature values before imputation: {int(X.isna().sum().sum()):,}")
    print(f"Duplicate rows removed: {profile['duplicate_rows_removed']:,}")
    print(f"Train rows: {len(X_train):,}; test rows: {len(X_test):,}")

    metrics = train_evaluate_save(X_train, X_test, y_train, y_test, PROJECT_DIR)
    observations, winner_text = make_observations(metrics)
    observations.to_csv(results_dir / "model_observations.csv", index=False)
    update_readme(metrics, observations, winner_text, X, y, profile)

    print("\nFinished. Generated files:")
    print("  test_data.csv")
    print("  model/*.joblib")
    print("  results/model_metrics.csv")
    print("  results/model_metric_comparison.png")
    print("  results/confusion_matrices.png")
    print("  results/class_distribution.png")
    print("  README.md (results section updated)")
    print("\n" + winner_text)
    print("\nBefore submission: review the outputs, add your GitHub URL and your own BITS Virtual Lab execution screenshot to the PDF.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise
