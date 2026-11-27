# Adult Income Classification using Five Machine Learning Models

## 1. Problem statement

The objective is to build and compare five supervised classification models that predict whether an individual's annual income is `>50K` or `<=50K` using census-related attributes. The work compares Logistic Regression, Decision Tree, K-Nearest Neighbors (KNN), Gaussian Naive Bayes, and Random Forest on the same dataset and the same stratified hold-out test set.

## 2. Dataset description

- **Dataset:** Adult (Census Income)
- **Source:** UCI Machine Learning Repository, dataset ID 2: https://archive.ics.uci.edu/dataset/2/adult
- **Task:** Binary classification
- **Target:** `income` (`>50K` or `<=50K`)
- **Original size:** 48,842 records and 14 predictor features across the official `adult.data` and labelled `adult.test` files supplied in `data/adult.zip`.
- **Feature types:** 6 numeric and 8 categorical predictor features.
- **Numeric features:** `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, and `hours-per-week`.
- **Categorical features:** `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, and `native-country`.
- **Why selected:** It exceeds the assignment minimum of 1,000 instances and 12 predictor features, combines numeric and categorical columns, contains missing values that require handling, and has a class distribution that can be examined before model evaluation.
- **Citation:** Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

The two official source files are combined before a fresh stratified 80:20 split. The loader skips the comment line in `adult.test` and normalizes its trailing period in class labels during cleaning. The script reports exact row counts, duplicates, missing values, and class distribution in `results/`.

## 3. GitHub repository link

**Repository URL:** `https://github.com/VedadriHarith-bits/ML-Assignment-2`

The repository should include the complete source code, `requirements.txt`, this `README.md`, `data/adult.zip` (the original UCI data archive), `test_data.csv`, five compressed saved model files, and the generated result graphs/tables. Commit your own incremental work and confirm that the repository is public or accessible to the evaluator.

## 4. Preprocessing methodology

1. Trim whitespace from text values and convert the Adult dataset's `?` markers to missing values.
2. Remove rows with a missing target and remove fully duplicated records. The script records the number removed.
3. Identify numeric and categorical predictor columns separately.
4. Split data into 80% training and 20% testing using `stratify=y` and `random_state=42` to preserve the class proportions.
5. For numeric features, impute missing values with the training median and apply `StandardScaler`.
6. For categorical features, impute missing values with the training mode and apply one-hot encoding.
7. Fit preprocessing only inside each model's scikit-learn `Pipeline`, so the imputer, scaler, and encoder learn from training data only.

`test_data.csv` contains the held-out 20% test partition including its target labels. It is for reproducibility and must not be used to fit preprocessing or models.

## 5. Models and evaluation metrics

All five models use the same 80:20 split and preprocessing design:

- Logistic Regression (`max_iter=2000`)
- Decision Tree (`min_samples_leaf=2`)
- K-Nearest Neighbors (`n_neighbors=5`)
- Gaussian Naive Bayes
- Random Forest (`n_estimators=200`, `min_samples_leaf=2`)

The positive class is `>50K`. The assignment metrics are Accuracy, ROC AUC, Precision, Recall, F1-score, and Matthews Correlation Coefficient (MCC). The complete numerical results are generated in `results/model_metrics.csv`.

<!-- RESULTS:START -->

### Dataset profile after cleaning

- Records retained: **48,790**
- Predictor features: **14** (6 numeric and 8 categorical)
- Missing target rows removed: **0**
- Exact duplicate rows removed: **52**
- Missing predictor values before imputation: **6,456**

### Class distribution before train-test split

| Income class | Count | Percentage |
|---|---:|---:|
| <=50K | 37109 | 76.06% |
| >50K | 11681 | 23.94% |

### Evaluation metrics

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8520 | 0.9081 | 0.7304 | 0.6053 | 0.6620 | 0.5724 |
| Decision Tree | 0.8342 | 0.7913 | 0.6762 | 0.5899 | 0.6301 | 0.5259 |
| K-Nearest Neighbors | 0.8389 | 0.8667 | 0.6835 | 0.6092 | 0.6442 | 0.5420 |
| Naive Bayes | 0.5990 | 0.8174 | 0.3672 | 0.9336 | 0.5271 | 0.3736 |
| Random Forest | 0.8669 | 0.9212 | 0.7730 | 0.6284 | 0.6933 | 0.6147 |

### Model observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Accuracy=0.852, AUC=0.908, F1=0.662, MCC=0.572; precision is higher than recall, so the model is more selective when predicting the >50K class. |
| Decision Tree | Accuracy=0.834, AUC=0.791, F1=0.630, MCC=0.526; precision is higher than recall, so the model is more selective when predicting the >50K class. |
| K-Nearest Neighbors | Accuracy=0.839, AUC=0.867, F1=0.644, MCC=0.542; precision is higher than recall, so the model is more selective when predicting the >50K class. |
| Naive Bayes | Accuracy=0.599, AUC=0.817, F1=0.527, MCC=0.374; recall is higher than precision, so it identifies more >50K cases but also makes more false-positive predictions. |
| Random Forest | Accuracy=0.867, AUC=0.921, F1=0.693, MCC=0.615; precision is higher than recall, so the model is more selective when predicting the >50K class. |
| **Overall Winner** | Random Forest is the overall winner under the stated selection rule (highest F1; ties are broken by AUC and then MCC). Its F1 is 0.693, AUC is 0.921, and MCC is 0.615. |

### Metric comparison graph

![Comparison of all six evaluation metrics for the five classifiers](results/model_metric_comparison.png)

### Confusion matrices

![Confusion matrices for the five classifiers](results/confusion_matrices.png)

### Class distribution

![Distribution of the two income classes](results/class_distribution.png)

<!-- RESULTS:END -->

## 6. Visualizations

The run creates (the five fitted pipelines are saved with Joblib compression to keep repository files manageable):

- `results/class_distribution.png` - target class distribution before splitting.
- `results/model_metric_comparison.png` - comparison of all six metrics across the five models.
- `results/confusion_matrices.png` - confusion matrices for the five classifiers.

Include at least the metric comparison graph in the assignment PDF, as requested.

## 7. Execution instructions

### Environment

Python 3.10 or later is recommended.

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the assignment

You can run the Python script directly:

```bash
python run_assignment.py
```

Or open `notebooks/Adult_Income_Classification.ipynb` in BITS Virtual Lab and execute the cells from top to bottom. The notebook installs dependencies, runs the complete script, and displays the generated outputs.

By default, the script reads the bundled original UCI archive at `data/adult.zip`; no dataset download or internet connection is required. It combines `adult.data` and `adult.test` automatically. You can also supply a local headered CSV containing all feature columns and the target column named `income`:

```bash
python run_assignment.py --csv-path path/to/adult.csv
```

### Expected generated files

```text
adult_income_classification/
|-- README.md
|-- requirements.txt
|-- run_assignment.py
|-- data/adult.zip
|-- notebooks/Adult_Income_Classification.ipynb
|-- test_data.csv
|-- model/
|   |-- training.py
|   |-- logistic_regression.joblib
|   |-- decision_tree.joblib
|   |-- knearest_neighbors.joblib
|   |-- naive_bayes.joblib
|   |-- random_forest.joblib
|-- results/
    |-- model_metrics.csv
    |-- model_observations.csv
    |-- model_metric_comparison.png
    |-- confusion_matrices.png
    |-- class_distribution.png
    |-- class_distribution.csv
    |-- missing_values_by_feature.csv
    |-- dataset_profile.json
    |-- split_summary.json
```

## 8. Interpretation notes

Accuracy alone can hide weak performance on a minority class. Compare Precision, Recall, F1, AUC, and MCC together. The generated overall winner is selected by highest F1-score, with AUC and then MCC as tie-breakers. Explain the trade-off using the observed test results rather than assuming one algorithm is always best.

## 9. Academic integrity and final checks

Use this repository as a learning scaffold: read the code, run every step in your BITS Virtual Lab account, verify the metrics, and be prepared to explain the preprocessing and algorithms. Do not claim execution or results that you did not personally reproduce. Add your own meaningful Git commits as you work. Capture your own BITS Virtual Lab execution screenshot; a screenshot cannot be generated on your behalf.
