# How to understand and explain this assignment

## What is the prediction problem?

Each row represents an adult census record. The predictors describe attributes such as age, education, work class, occupation, and hours worked per week. The target label is the income band: `>50K` or `<=50K`. This is binary classification because there are two possible labels.

## Why inspect missing values and duplicates?

Many machine-learning estimators cannot directly process missing values. The Adult data marks some missing categorical values with `?`; the script turns these into real missing values (`NaN`). Exact duplicate rows are counted and removed before splitting. Missing predictors are not filled using the entire dataset: their imputation rules are learned from the training partition only.

## Why use stratified 80:20 splitting?

The target classes are not equally represented. Stratification aims to preserve approximately the same class proportions in training and testing. The fixed seed `42` makes the split repeatable.

## Why different preprocessing for numeric and categorical columns?

- Numeric columns: median imputation is robust to skewed numeric distributions; StandardScaler puts features on comparable scales, which is important for distance-based KNN and helpful for Logistic Regression.
- Categorical columns: mode imputation fills missing categories; one-hot encoding turns categories into numeric indicator columns without imposing a fake numeric order.
- Gaussian Naive Bayes needs dense numeric input, so the one-hot encoder is configured for dense output.

## What does each algorithm do?

- **Logistic Regression:** estimates class probabilities from a weighted combination of features. It is a linear decision-boundary model.
- **Decision Tree:** learns a sequence of feature-based split rules. It can capture non-linear relationships but may overfit if unconstrained.
- **K-Nearest Neighbors:** predicts using the labels of nearby training examples. Scaling matters because the algorithm uses distances.
- **Gaussian Naive Bayes:** applies Bayes' theorem with a conditional-independence assumption and Gaussian likelihoods for transformed features.
- **Random Forest:** averages many decision trees trained on bootstrapped samples and feature subsets, often reducing the variance of a single tree.

## How to interpret the six metrics

- **Accuracy:** fraction of all predictions that are correct.
- **AUC:** ability to rank positive examples above negative examples across classification thresholds.
- **Precision:** among records predicted as `>50K`, the fraction that are truly `>50K`.
- **Recall:** among truly `>50K` records, the fraction found by the model.
- **F1:** harmonic mean of precision and recall.
- **MCC:** correlation between true and predicted labels; it uses all four confusion-matrix cells and is useful when classes are imbalanced.

Use the actual values in `results/model_metrics.csv`. A model with the highest accuracy is not automatically the best model when one class is more common.

## Questions to be ready for in a viva

1. Why is this a binary classification task?
2. How many predictors and rows remain after cleaning?
3. Which features are numeric and which are categorical?
4. How were `?` values handled?
5. Why was the split stratified?
6. How does the Pipeline prevent preprocessing leakage?
7. Why is feature scaling particularly important for KNN?
8. What is the difference between precision and recall?
9. What does an MCC near zero indicate?
10. Which model won on your test set, and why does the chosen metric-based rule support that conclusion?
