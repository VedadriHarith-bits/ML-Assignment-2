# Start here - Machine Learning Assignment 2

This project is a runnable learning scaffold for the BITS M.Tech Machine Learning classification assignment. Read the code and learning guide, run it in your own BITS Virtual Lab, inspect the actual outputs, and write observations you can explain. Do not submit unverified placeholder text or results from the synthetic smoke test.

## Run in BITS Virtual Lab

1. Upload and extract `adult_income_classification_assignment_pack.zip` in your BITS Virtual Lab workspace. Open the extracted `adult_income_classification` folder.
2. Open a terminal with that folder as the current directory and install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Execute the project:

   ```bash
   python run_assignment.py
   ```

   The project includes the original UCI source archive at `data/adult.zip`. The script reads `adult.data` and `adult.test`, combines them, skips the comment line in the test file, and normalizes the target labels. Internet access is not required. Alternatively, use `python run_assignment.py --csv-path path/to/adult.csv` with a headered CSV.

4. Wait for all five training messages to finish. Confirm that `test_data.csv`, five `model/*.joblib` files, `results/model_metrics.csv`, and the three PNG graphs are present. The script fills the results section in `README.md` from this actual run.
5. Open `notebooks/Adult_Income_Classification.ipynb` in BITS Virtual Lab and run the cells from top to bottom if you prefer a notebook-based execution. The notebook expects to run from the project folder.

## What the project performs

- Converts `?` placeholders to missing values, reports missing-value counts, removes rows with missing target labels, and removes exact duplicate records.
- Uses a stratified 80:20 train-test split and fixed random seed 42.
- Fits median imputation and scaling for numeric columns, and most-frequent imputation and one-hot encoding for categorical columns, inside each model pipeline. The preprocessing is fit only on training data.
- Trains Logistic Regression, Decision Tree, K-Nearest Neighbors, Gaussian Naive Bayes, and Random Forest on the same split.
- Calculates Accuracy, ROC AUC, Precision, Recall, F1, and MCC for each model, using `>50K` as the positive class.
- Saves metrics, model observations, a metric comparison graph, confusion matrices, a class-distribution graph, the held-out test CSV, and fitted model files.

## Before you submit

- Review `docs/LEARNING_GUIDE.md` so you can explain every algorithm, preprocessing operation, and metric.
- Replace the GitHub URL placeholder in `README.md` after pushing the project to your own repository.
- Check the real result values and rewrite any observations that you cannot explain. Never use the smoke-test output as your assignment result.
- Capture your own screenshot while the project is executing in BITS Virtual Lab. Do not use a fabricated or locally simulated screenshot.
- Prepare one PDF in the exact order specified in `docs/SUBMISSION_CHECKLIST.md`: GitHub repository link, BITS Virtual Lab execution screenshot, then the complete README content.

The assignment brief gives the submission deadline as **27 November 2026, 23:59**.
