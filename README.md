# Data Science Final Project (Project II): Home Credit Default Risk

## Project Overview

This project builds a leak-free, end-to-end binary classification pipeline to predict whether a loan applicant will face payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`) using the Home Credit Default Risk dataset (`307,511` training rows and `122` features).

## Project Contribution

This project was developed collaboratively. Each team member contributed to different aspects of the data science workflow, including data analysis, model development, evaluation, and project documentation.

The objective is to build a reliable machine learning solution that helps identify applicants who may face difficulties in repaying their loans.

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

| Model Name                                    | CV ROC-AUC (mean ± std) | Test ROC-AUC | Default (0.50) P / R / F1 | Tuned Thresh |   Tuned P / R / F1    | Test Log-Loss | Test Brier Score |
| :-------------------------------------------- | :---------------------: | :----------: | :-----------------------: | :----------: | :-------------------: | :-----------: | :--------------: |
| Vanilla LR (C=1e5, balanced)                  |     0.7481 ± 0.0065     |    0.7518    |   0.163 / 0.689 / 0.264   |     0.70     | 0.256 / 0.350 / 0.296 |    0.5904     |      0.2022      |
| Ridge LR (L2, C=10.0, balanced)               |     0.7481 ± 0.0065     |    0.7519    |   0.163 / 0.690 / 0.264   |     0.69     | 0.248 / 0.365 / 0.295 |    0.5901     |      0.2021      |
| Lasso LR (L1, C=0.1, balanced)                |   **0.7486 ± 0.0063**   |    0.7521    |   0.163 / 0.689 / 0.264   |     0.69     | 0.247 / 0.364 / 0.295 |    0.5900     |      0.2021      |
| Decision Tree (max_depth=6, balanced)         |     0.7237 ± 0.0048     |    0.7290    |   0.158 / 0.622 / 0.253   |     0.62     | 0.202 / 0.445 / 0.278 |    0.6052     |      0.2085      |
| Random Forest (150 trees, depth=12, balanced) |     0.7472 ± 0.0061     |  **0.7522**  |   0.173 / 0.642 / 0.273   |     0.60     | 0.230 / 0.415 / 0.296 |    0.5603     |      0.1881      |
