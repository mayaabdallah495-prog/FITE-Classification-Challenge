# Kaggle Classification Challenge — MLOps Project

## Project Description
This project builds a complete, reproducible machine-learning pipeline for a
multi-class classification problem. It goes from raw data exploration all the way
to a final Kaggle submission, and it follows professional MLOps practices:
experiment tracking with **MLflow**, data versioning with **DVC**, automatic
model/artifact saving, fixed random seeds, and a clean, well-documented notebook.

## Competition Overview
The task is a supervised **multi-class classification** challenge on Kaggle.
Each row must be assigned to one of three classes (`class1`, `class2`, `class3`).
The evaluation metric is **accuracy**, and predictions are submitted as a
`submission.csv` file containing an `ID` column and a predicted `target` column.

## Dataset
- `train_data.csv` — labeled training data.
- `test_data.csv` — unlabeled data used for the final submission.
- **21 anonymized features** (`f1`–`f20` plus one extra), an `ID` column, and a
  `target` column with three classes.
- The features are anonymized, so the solution relies on data analysis and
  modeling rather than domain knowledge.

## Workflow
1. Import libraries and configure the project (seeds, folders, MLflow).
2. Load the dataset.
3. Data exploration (EDA).
4. Data cleaning and outlier analysis.
5. Encoding and cross-validation setup.
6. Baseline CatBoost model.
7. Feature engineering and feature-selection experiments.
8. Hyperparameter optimization with Optuna.
9. Additional models (LightGBM, XGBoost).
10. Ensemble learning.
11. Pseudo labeling.
12. Final training, submission, MLflow tracking, model/preprocessing saving, and DVC.

## Feature Engineering
- Feature-selection experiments (removing `f19`, keeping only the top features).
- Interaction features (products and ratios of the strongest features:
  `f10`, `f14`, `f9`).
- Polynomial features (degree-2) built from the top features.

## Models Used
- **CatBoost** — main model.
- **LightGBM** — second gradient-boosting model for diversity.
- **XGBoost** — third model used in the 3-model ensemble.
- **Ensembles** — CatBoost + LightGBM, and CatBoost + LightGBM + XGBoost.
- **Pseudo-label model** — final CatBoost trained on original data plus
  high-confidence test predictions.

## Validation Strategy
- **Stratified K-Fold (5 folds)** for all main experiments.
- **Repeated Stratified K-Fold (5×5 = 25 folds)** to confirm the model is stable
  and the score is not luck.

## Optuna
Optuna searches automatically for the best CatBoost hyperparameters
(`iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, `random_strength`,
`bagging_temperature`, `border_count`) over 30 trials, maximizing
cross-validation accuracy. The best parameters are saved and logged to MLflow.

## Pseudo Labeling
The CatBoost + LightGBM ensemble predicts the test set, and the samples with
confidence above **0.995** are treated as extra labeled data. The final model is
retrained on the original training data plus these pseudo-labeled samples.

## Ensemble
Model probabilities (`predict_proba`) are averaged so that the individual errors
of each model partly cancel out, producing predictions that are more accurate and
more stable than any single model.

## MLflow
Every experiment (Baseline CatBoost, Tuned CatBoost, LightGBM, Ensemble,
Pseudo Labeling, and more) is logged to MLflow at `sqlite:///mlflow.db`:
parameters, cross-validation accuracy, standard deviation, F1, training time, and
artifacts (models, submissions, feature importance, preprocessing objects).
Launch the dashboard to compare all runs:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## DVC
The datasets are versioned with DVC and are **never** committed to Git — only the
small pointer files and `.dvcignore` are committed.
```bash
dvc init

dvc add train_data.csv
dvc add test_data.csv

git add train_data.csv.dvc test_data.csv.dvc .dvcignore .gitignore
git commit -m "Track datasets with DVC (data not committed)"
```

## How to Run
1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `train_data.csv` and `test_data.csv` in the project root
   (or run `dvc pull` — see below).
3. Open and run `Kaggle_Classification_Challenge.ipynb` from top to bottom.
4. The final predictions are written to `submission.csv` (and copied to
   `outputs/`), and all runs appear in the MLflow UI.

## Folder Structure
```
.
├── Kaggle_Classification_Challenge.ipynb   # main notebook
├── README.md
├── requirements.txt
├── .dvcignore
├── .gitignore
├── train_data.csv        # tracked by DVC (not committed)
├── test_data.csv         # tracked by DVC (not committed)
├── models/               # saved trained models + ensemble metadata
├── preprocessing/        # LabelEncoder, feature lists, transformers
├── artifacts/            # feature importance, selected features, Optuna params
├── outputs/              # submissions + experiment summary
├── figures/              # saved plots
└── mlruns/               # MLflow artifact store
```

## Requirements
All dependencies with pinned versions are listed in `requirements.txt`
(numpy, pandas, scikit-learn, catboost, lightgbm, xgboost, optuna, mlflow, dvc, …).

---

A new teammate can download the exact same datasets by cloning the repository and running `dvc pull`, which fetches the data referenced by the committed `.dvc` files. This works because the `.dvc` pointer files and `.dvcignore` are tracked in Git while the raw datasets are stored and retrieved through DVC remote storage.
