# Phase 6: Generate README.md and reproducible Jupyter Notebook
# Run from project root: python src/phase6_build_docs.py

import json
import os

os.makedirs('notebooks', exist_ok=True)

readme_text = """# Data Science Final Project (Project II): Home Credit Default Risk

## Project Overview
This project builds a leak-free, end-to-end binary classification pipeline to predict whether a loan applicant will face payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`) using the Home Credit Default Risk dataset (`307,511` training rows and `122` features).

## Repository Structure

    DS_Final_Project_2/
    ├── notebooks/
    │   └── Home_Credit_Pipeline.ipynb
    ├── src/
    │   ├── audit_data.py
    │   ├── phase1_cleaning.py
    │   ├── phase2_eda.py
    │   ├── phase3_features.py
    │   ├── phase4_modeling.py
    │   ├── phase5_evaluation.py
    │   └── phase6_build_docs.py
    ├── reports/
    │   ├── figures/
    │   ├── model_leaderboard.csv
    │   ├── odds_ratios_lasso.csv
    │   └── DS_Final_Project_Report.pdf
    ├── slides/
    ├── .gitignore
    ├── requirements.txt
    └── README.md

## Setup and Dataset Download Instructions
1. Clone this repository and install the pinned dependencies:

       pip install -r requirements.txt

2. Download the dataset archive (`home-credit-default-risk`) directly from Google Classroom (GCR) and extract `application_train.csv`, `application_test.csv`, and `HomeCredit_columns_description.csv` into the `data/` folder (excluded from Git via `.gitignore`).
3. Run the pipeline scripts in order from the project root:

       python src/audit_data.py
       python src/phase1_cleaning.py
       python src/phase2_eda.py
       python src/phase3_features.py
       python src/phase4_modeling.py
       python src/phase5_evaluation.py

## Final Held-Out Test Leaderboard
| Model Name | CV ROC-AUC (mean ± std) | Test ROC-AUC | Default (0.50) P / R / F1 | Tuned Thresh | Tuned P / R / F1 | Test Log-Loss | Test Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla LR (C=1e5, balanced) | 0.7481 ± 0.0065 | 0.7518 | 0.163 / 0.689 / 0.264 | 0.70 | 0.256 / 0.350 / 0.296 | 0.5904 | 0.2022 |
| Ridge LR (L2, C=10.0, balanced) | 0.7481 ± 0.0065 | 0.7519 | 0.163 / 0.690 / 0.264 | 0.69 | 0.248 / 0.365 / 0.295 | 0.5901 | 0.2021 |
| Lasso LR (L1, C=0.1, balanced) | **0.7486 ± 0.0063** | 0.7521 | 0.163 / 0.689 / 0.264 | 0.69 | 0.247 / 0.364 / 0.295 | 0.5900 | 0.2021 |
| Decision Tree (max_depth=6, balanced) | 0.7237 ± 0.0048 | 0.7290 | 0.158 / 0.622 / 0.253 | 0.62 | 0.202 / 0.445 / 0.278 | 0.6052 | 0.2085 |
| Random Forest (150 trees, depth=12, balanced) | 0.7472 ± 0.0061 | **0.7522** | 0.173 / 0.642 / 0.273 | 0.60 | 0.230 / 0.415 / 0.296 | 0.5603 | 0.1881 |
"""

with open('README.md', 'w', encoding='utf-8') as f:
    f.write(readme_text)

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()]
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()]
    }

cells = [
    md_cell("# Home Credit Default Risk: End-to-End Leak-Free Classification Pipeline\nThis notebook reproduces all six phases of the Data Science Final Project using standard syllabus libraries."),
    md_cell("## Phase 1: Data Audit and Leak-Free Cleaning\nWe verify dataset dimensions (`307,511 x 122` train, `48,744 x 121` test), perform a stratified 70/15/15 split before fitting any transformations, fix the `365243` employment sentinel, drop features with >60% missingness, cap 99th percentile outliers, and apply median/mode imputation."),
    code_cell("import subprocess\nsubprocess.run(['python', 'src/phase1_cleaning.py'], check=True)"),
    md_cell("## Phase 2: Exploratory Data Analysis and Statistical Testing\nWe analyze class imbalance (`91.93%` Class 0 vs `8.07%` Class 1), run Mann-Whitney U, Welch t-tests, and Chi-Square tests on key risk drivers, and audit multicollinearity across predictors."),
    code_cell("subprocess.run(['python', 'src/phase2_eda.py'], check=True)"),
    md_cell("## Phase 3: Domain Feature Engineering, Encoding, and Scaling\nWe engineer 7 financial ratios (including External Source Mean and Goods Price Ratio), remove exact duplicate missingness indicators, frequency encode high-cardinality Organization Type, and apply RobustScaler plus OneHotEncoder via ColumnTransformer."),
    code_cell("subprocess.run(['python', 'src/phase3_features.py'], check=True)"),
    md_cell("## Phase 4: OLS Diagnostic and Binary Classification Modeling\nWe empirically demonstrate why OLS Linear Regression fails on a binary target (out-of-range predictions and Breusch-Pagan heteroscedasticity), then train Vanilla LR, Ridge LR, Lasso LR, Decision Tree, and Random Forest using `class_weight='balanced'`."),
    code_cell("subprocess.run(['python', 'src/phase4_modeling.py'], check=True)"),
    md_cell("## Phase 5: 5-Fold Stratified CV, Threshold Tuning, Leaderboard, and Odds Ratios\nWe run 5-fold Stratified Cross-Validation, tune F1 thresholds on the validation set, evaluate all models on the held-out test set, and interpret Lasso Odds Ratios."),
    code_cell("subprocess.run(['python', 'src/phase5_evaluation.py'], check=True)"),
    md_cell("## Final Leaderboard Summary\nLoad the saved leaderboard and Odds Ratios tables generated in `reports/`."),
    code_cell("import pandas as pd\ndisplay(pd.read_csv('reports/model_leaderboard.csv'))\ndisplay(pd.read_csv('reports/odds_ratios_lasso.csv').head(15))")
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.14"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open('notebooks/Home_Credit_Pipeline.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print("Generated README.md and notebooks/Home_Credit_Pipeline.ipynb successfully.")