## Comment Category Prediction Challenge

This repository contains a complete, milestone-based Kaggle project for the **Comment Category Prediction Challenge**. The goal is to build, evaluate, and compare multiple text + tabular machine learning models to predict one of **4 comment label classes**.

All experiments are implemented as **Jupyter notebooks** with a shared utilities module and a consistent preprocessing pipeline. Each notebook is self-contained and can be run independently.

---

## Milestones and Notebooks

### Milestone 1 — Data & Preprocessing (Due Feb 15, 2026)

- `01_data_loading.ipynb` — Load CSV files, inspect shapes, dtypes, nulls, duplicates, and target distribution. Save a textual data summary report to `./outputs/data_summary.txt`.
- `02_eda.ipynb` — Exploratory data analysis (EDA): target distribution, text statistics, numeric feature analysis, binary feature behavior, temporal patterns, and basic statistical tests.
- `03_preprocessing.ipynb` — Data cleaning, feature engineering (text, datetime, engagement, interactions), label encoding, train/validation split, and saving processed arrays to `./processed/`.

### Milestone 2 — Linear Models (Due Feb 22, 2026)

- `04_linear_models.ipynb` — Train and tune linear models (Logistic Regression, Ridge Classifier, SGD variants) using stratified 5-fold cross-validation. Save the best linear model to `./models/best_linear_model.pkl`.

### Milestone 3 — Dimensionality Reduction & Classic ML (Due Mar 1, 2026)

- `05_dimensionality_reduction.ipynb` — PCA, TruncatedSVD (LSA), UMAP, SelectKBest, and Mutual Information; save reduced feature sets.
- `06_naive_bayes_knn_svm.ipynb` — Naive Bayes, KNN, and SVM models on full and reduced features; update unified leaderboard and save top models.

### Milestone 4 — Ensembles & MLP (Due Mar 8, 2026)

- `07_ensemble_models.ipynb` — Bagging, boosting (LightGBM, XGBoost, AdaBoost), and stacking with Optuna-based tuning; feature importance plots and leaderboard updates.
- `08_mlp.ipynb` — Multi-layer perceptrons (sklearn MLPClassifier, optionally PyTorch/Keras), hyperparameter tuning, and leaderboard updates.

### Milestone 5 — Final Pipeline & Submission (Due Mar 15, 2026)

- `09_final_pipeline.ipynb` — Final cleaned pipeline, top models retrained, final ensemble, evaluation, error analysis, and global leaderboard.
- `10_submission.ipynb` — Apply final pipeline to `test.csv` and generate Kaggle-ready `submission.csv`.

---

## Milestone Tracker

| Milestone | Notebook(s)                               | Due Date       | Status  |
|----------:|-------------------------------------------|----------------|---------|
| 1         | 01, 02, 03                                | 2026-02-15     | Pending |
| 2         | 04                                        | 2026-02-22     | Pending |
| 3         | 05, 06                                    | 2026-03-01     | Pending |
| 4         | 07, 08                                    | 2026-03-08     | Pending |
| 5         | 09, 10                                    | 2026-03-15     | Pending |

Update the **Status** column as you complete each milestone.

---

## Folder Structure

```text
.
├─ data/         # Raw CSV files (train.csv, test.csv, sample_submission.csv)
├─ models/       # Saved model files (.pkl, .pt, .bin)
├─ outputs/      # Figures, plots, leaderboard.csv, submission.csv, reports
├─ processed/    # Preprocessed arrays and feature matrices (.pkl)
├─ utils.py      # Shared helper functions (I/O, evaluation, plotting)
├─ 01_data_loading.ipynb
├─ 02_eda.ipynb
├─ 03_preprocessing.ipynb
├─ 04_linear_models.ipynb
├─ 05_dimensionality_reduction.ipynb
├─ 06_naive_bayes_knn_svm.ipynb
├─ 07_ensemble_models.ipynb
├─ 08_mlp.ipynb
├─ 09_final_pipeline.ipynb
├─ 10_submission.ipynb
└─ requirements.txt
```

---

## Competition Metric and Goal

- **Problem type**: Multiclass text + tabular classification (4 label classes).
- **Primary metrics**:
  - **Accuracy**
  - **Macro F1 score**
- Secondary diagnostics:
  - Per-class precision, recall, and F1 scores.
  - Confusion matrices for understanding error patterns.

The goal is to design a robust pipeline with strong **macro F1** performance while maintaining interpretability and reproducibility.

---

## How to Run the Project

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare data**

   - Download the competition data from Kaggle.
   - Place `train.csv`, `test.csv`, and `sample_submission.csv` in the `./data/` folder.

3. **Recommended execution order**

   1. `01_data_loading.ipynb`
   2. `02_eda.ipynb`
   3. `03_preprocessing.ipynb`
   4. `04_linear_models.ipynb`
   5. `05_dimensionality_reduction.ipynb`
   6. `06_naive_bayes_knn_svm.ipynb`
   7. `07_ensemble_models.ipynb`
   8. `08_mlp.ipynb`
   9. `09_final_pipeline.ipynb`
   10. `10_submission.ipynb`

Each notebook:

- Uses `random_state=42` for reproducibility.
- Can be run independently by loading artifacts from `./processed/` and `./models/` where applicable.
- Ends with a short **summary cell** highlighting key findings or decisions.

---

## Leaderboard Summary (To Be Filled In)

A unified leaderboard is stored in `./outputs/leaderboard.csv` and is incrementally updated across milestones. Each row typically contains:

- `model_name`
- `accuracy`
- `macro_f1`
- `milestone`
- Optional metadata (e.g., feature set, dimensionality, notes)

You can summarize the final results here once all experiments are complete, e.g.:

- **Best single model**: (to be filled)
- **Best ensemble / stacking**: (to be filled)
- **Final validation macro F1**: (to be filled)

---

## Notes

- All models should account for potential **class imbalance** (e.g., `class_weight='balanced'` when supported).
- Text preprocessing and feature engineering are centralized in `03_preprocessing.ipynb` so that training notebooks focus on modeling and evaluation.
- For reproducibility, use `random_state=42` (or equivalent seeds) consistently across models and samplers.

