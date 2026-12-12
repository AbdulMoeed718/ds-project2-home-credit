# Phase 5: Evaluation, Threshold Optimization and Interpretability
# - 5-fold stratified CV uses X_train only
# - thresholds are tuned on X_val only
# - X_test is used once, for the final evaluation
# Run from the project root:  python src/phase5_evaluation.py

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, f1_score,
                             log_loss, brier_score_loss, roc_curve,
                             precision_recall_curve, confusion_matrix)

os.makedirs('reports/figures', exist_ok=True)

# ---------------------------------------------------------------
# Load data, labels, feature names and the 5 saved models
# ---------------------------------------------------------------
X_train = np.load('data/processed/X_train_final.npy')
X_val = np.load('data/processed/X_val_final.npy')
X_test = np.load('data/processed/X_test_final.npy')
y_train = pd.read_csv('data/processed/y_train.csv', index_col=0)['TARGET']
y_val = pd.read_csv('data/processed/y_val.csv', index_col=0)['TARGET']
y_test_series = pd.read_csv('data/processed/y_test.csv', index_col=0)['TARGET']
y_train = y_train.values
y_val = y_val.values
y_test = y_test_series.values

with open('data/processed/feature_names.txt') as f:
    feature_names = [line.strip() for line in f]

model_names = ['Vanilla LR', 'Ridge LR', 'Lasso LR', 'Decision Tree', 'Random Forest']
full_names = {
    'Vanilla LR': 'Vanilla LR (C=1e5, balanced)',
    'Ridge LR': 'Ridge LR (L2, C=10.0, balanced)',
    'Lasso LR': 'Lasso LR (L1, C=0.1, balanced)',
    'Decision Tree': 'Decision Tree (max_depth=6, balanced)',
    'Random Forest': 'Random Forest (150 trees, depth=12, balanced)'}
files = {
    'Vanilla LR': 'vanilla_lr.joblib',
    'Ridge LR': 'ridge_lr.joblib',
    'Lasso LR': 'lasso_lr.joblib',
    'Decision Tree': 'decision_tree.joblib',
    'Random Forest': 'random_forest.joblib'}

models = {}
for name in model_names:
    models[name] = joblib.load('data/processed/models/' + files[name])

print('X_train:', X_train.shape, ' X_val:', X_val.shape, ' X_test:', X_test.shape)

# ---------------------------------------------------------------
# 1. 5-fold stratified cross-validation (ROC-AUC) on X_train
# ---------------------------------------------------------------
def make_model(name):
    if name == 'Vanilla LR':
        return LogisticRegression(C=1e5, solver='lbfgs', max_iter=500,
                                  class_weight='balanced', random_state=42)
    if name == 'Ridge LR':
        return LogisticRegression(C=10.0, solver='lbfgs', max_iter=500,
                                  class_weight='balanced', random_state=42)
    if name == 'Lasso LR':
        return LogisticRegression(l1_ratio=1.0, C=0.1, solver='liblinear', max_iter=500,
                                  class_weight='balanced', random_state=42)
    if name == 'Decision Tree':
        return DecisionTreeClassifier(max_depth=6, class_weight='balanced',
                                      random_state=42)
    return RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=20,
                                  class_weight='balanced', n_jobs=-1, random_state=42)

print()
print('========== 1. 5-FOLD STRATIFIED CV (ROC-AUC) ==========', flush=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_mean = {}
cv_std = {}
for name in model_names:
    fold_aucs = []
    fold_number = 0
    for train_idx, valid_idx in skf.split(X_train, y_train):
        fold_number = fold_number + 1
        model = make_model(name)
        model.fit(X_train[train_idx], y_train[train_idx])
        prob = model.predict_proba(X_train[valid_idx])[:, 1]
        auc = roc_auc_score(y_train[valid_idx], prob)
        fold_aucs.append(auc)
        print(name, 'fold', fold_number, 'AUC:', round(auc, 4), flush=True)
    cv_mean[name] = np.mean(fold_aucs)
    cv_std[name] = np.std(fold_aucs)
    print(name, 'CV AUC:', round(cv_mean[name], 4), '+/-', round(cv_std[name], 4), flush=True)

# the winner is chosen with CV (training data), not with the test set
winner = model_names[0]
for name in model_names:
    if cv_mean[name] > cv_mean[winner]:
        winner = name
print()
print('Best model by mean CV AUC:', winner)

# ---------------------------------------------------------------
# 2. Threshold tuning on X_val only (maximise class-1 F1)
# ---------------------------------------------------------------
print()
print('========== 2. THRESHOLD TUNING ON X_val ==========')
thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
tuned_t = {}
for name in model_names:
    val_prob = models[name].predict_proba(X_val)[:, 1]
    best_f1 = -1
    best_t = 0.5
    for t in thresholds:
        pred = (val_prob >= t).astype(int)
        f1 = f1_score(y_val, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    tuned_t[name] = best_t
    print(name, '-> best threshold:', best_t, ' val F1:', round(best_f1, 4))

# ---------------------------------------------------------------
# 3. Final evaluation on X_test and the leaderboard
# ---------------------------------------------------------------
def prf(y_true, prob, t):
    pred = (prob >= t).astype(int)
    p = precision_score(y_true, pred, zero_division=0)
    r = recall_score(y_true, pred, zero_division=0)
    f = f1_score(y_true, pred, zero_division=0)
    return p, r, f

print()
print('========== 3. TEST SET EVALUATION ==========')
test_prob = {}
rows = []
test_auc = {}
for name in model_names:
    prob = models[name].predict_proba(X_test)[:, 1]
    test_prob[name] = prob
    test_auc[name] = roc_auc_score(y_test, prob)
    p1, r1, f1_1 = prf(y_test, prob, 0.50)
    p2, r2, f1_2 = prf(y_test, prob, tuned_t[name])
    rows.append({
        'Model Name': full_names[name],
        'CV ROC-AUC (mean ± std)': str(round(cv_mean[name], 4)) + ' ± ' + str(round(cv_std[name], 4)),
        'Test ROC-AUC': round(test_auc[name], 4),
        'Default (0.50) P / R / F1': str(round(p1, 3)) + ' / ' + str(round(r1, 3)) + ' / ' + str(round(f1_1, 3)),
        'Tuned Thresh': tuned_t[name],
        'Tuned P / R / F1': str(round(p2, 3)) + ' / ' + str(round(r2, 3)) + ' / ' + str(round(f1_2, 3)),
        'Test Log-Loss': round(log_loss(y_test, prob), 4),
        'Test Brier Score': round(brier_score_loss(y_test, prob), 4)})

leaderboard = pd.DataFrame(rows)
print(leaderboard.to_string(index=False))
leaderboard.to_csv('reports/model_leaderboard.csv', index=False)
print('Saved reports/model_leaderboard.csv')
print('Test default rate (baseline for PR curve):', round(y_test.mean(), 4))
print('Note: class_weight=balanced pushes probabilities up, so log-loss and Brier')
print('are worse than for an unweighted model. They are not calibrated probabilities.')

# ---------------------------------------------------------------
# 4. Diagnostic plots
# ---------------------------------------------------------------
plt.figure(figsize=(8, 7))
for name in model_names:
    fpr, tpr, _ = roc_curve(y_test, test_prob[name])
    plt.plot(fpr, tpr, label=name + ' (AUC = ' + str(round(test_auc[name], 3)) + ')')
plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.500)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curves on the test set')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('reports/figures/07_combined_roc_curves.png', dpi=150)
plt.close()

plt.figure(figsize=(8, 7))
for name in model_names:
    prec, rec, _ = precision_recall_curve(y_test, test_prob[name])
    plt.plot(rec, prec, label=name)
plt.axhline(y_test.mean(), color='black', linestyle='--',
            label='Baseline default rate (' + str(round(y_test.mean(), 3)) + ')')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall curves on the test set')
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig('reports/figures/08_combined_pr_curves.png', dpi=150)
plt.close()

# confusion matrices for the winning model: default vs tuned threshold
win_prob = test_prob[winner]
pred_default = (win_prob >= 0.50).astype(int)
pred_tuned = (win_prob >= tuned_t[winner]).astype(int)
cm_default = confusion_matrix(y_test, pred_default)
cm_tuned = confusion_matrix(y_test, pred_tuned)

print()
print('Confusion matrix, ' + winner + ', threshold 0.50  [[TN, FP], [FN, TP]]:')
print(cm_default)
print('Confusion matrix, ' + winner + ', threshold ' + str(tuned_t[winner]) + '  [[TN, FP], [FN, TP]]:')
print(cm_tuned)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.heatmap(cm_default, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Pred 0', 'Pred 1'], yticklabels=['Actual 0', 'Actual 1'])
plt.title(winner + ' at threshold 0.50')
plt.subplot(1, 2, 2)
sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Pred 0', 'Pred 1'], yticklabels=['Actual 0', 'Actual 1'])
plt.title(winner + ' at tuned threshold ' + str(tuned_t[winner]))
plt.tight_layout()
plt.savefig('reports/figures/09_confusion_matrices_best.png', dpi=150)
plt.close()
print('Saved figures 07, 08 and 09 in reports/figures/')

# ---------------------------------------------------------------
# 5a. Odds ratios from the Lasso logistic regression
# ---------------------------------------------------------------
print()
print('========== 5a. ODDS RATIOS (Lasso LR, C=0.1) ==========')
lasso_coef = models['Lasso LR'].coef_[0]
odds = np.exp(lasso_coef)

# short meanings of some features, used for the plain-language column
meaning = {
    'EXT_SOURCE_MEAN': 'average of the 3 external credit scores',
    'EXT_SOURCE_1': 'external credit score 1',
    'EXT_SOURCE_2': 'external credit score 2',
    'EXT_SOURCE_3': 'external credit score 3',
    'AGE_YEARS': 'age of the applicant',
    'YEARS_EMPLOYED': 'years in current job',
    'DAYS_EMPLOYED_ANOM': 'pensioner / not employed flag',
    'CREDIT_INCOME_RATIO': 'loan size relative to income',
    'ANNUITY_INCOME_RATIO': 'repayment burden relative to income',
    'CREDIT_TERM': 'annuity per unit of credit (higher = shorter loan)',
    'GOODS_PRICE_RATIO': 'goods price relative to the loan amount',
    'EMPLOYED_AGE_RATIO': 'share of life spent employed',
    'INCOME_PER_FAMILY_MEMBER': 'income per family member',
    'REGION_RATING_CLIENT': 'rating of the client region',
    'REGION_RATING_CLIENT_W_CITY': 'rating of the client region and city',
    'DAYS_LAST_PHONE_CHANGE': 'days since last phone change',
    'YEARS_ID_PUBLISH': 'years since ID document was changed',
    'ORGANIZATION_TYPE_FREQ': 'how common the employer type is',
    'CODE_GENDER_M': 'applicant is male',
    'NAME_CONTRACT_TYPE_Revolving loans': 'revolving loan instead of cash loan',
    'NAME_EDUCATION_TYPE_Higher education': 'higher education',
    'FLAG_OWN_CAR_Y': 'owns a car',
    'FLAG_OWN_REALTY_Y': 'owns real estate'}

def is_binary(j):
    return len(np.unique(X_train[:, j])) <= 2

def make_table(indices):
    out = []
    for j in indices:
        if is_binary(j):
            kind = '0/1 flag'
        else:
            kind = 'scaled'
        change = (odds[j] - 1) * 100
        if lasso_coef[j] > 0:
            direction = 'raises'
        else:
            direction = 'lowers'
        if kind == '0/1 flag':
            text = 'having this (1 vs 0) ' + direction + ' default odds by ' + str(round(abs(change), 1)) + '%'
        else:
            text = '+1 scaled unit ' + direction + ' default odds by ' + str(round(abs(change), 1)) + '%'
        out.append([feature_names[j], kind, round(lasso_coef[j], 4), round(odds[j], 4),
                    text, meaning.get(feature_names[j], '')])
    return pd.DataFrame(out, columns=['feature', 'type', 'coef', 'odds_ratio',
                                      'effect', 'meaning'])

positive = np.where(lasso_coef > 0)[0]
negative = np.where(lasso_coef < 0)[0]
top_up = positive[np.argsort(-lasso_coef[positive])][:12]
top_down = negative[np.argsort(lasso_coef[negative])][:12]

print('Non-zero coefficients:', len(positive) + len(negative),
      ' (OR > 1:', len(positive), ' OR < 1:', len(negative), ')')
print()
print('Top 12 risk-INCREASING predictors (OR > 1):')
up_table = make_table(top_up)
print(up_table.to_string(index=False))
print()
print('Top 12 risk-DECREASING predictors (OR < 1):')
down_table = make_table(top_down)
print(down_table.to_string(index=False))
print()
print('Note: "scaled" features are RobustScaler units (about one IQR of the raw feature).')
pd.concat([up_table, down_table]).to_csv('reports/odds_ratios_lasso.csv', index=False)
print('Saved reports/odds_ratios_lasso.csv')

# ---------------------------------------------------------------
# 5b. Error analysis on the test set (winning model, tuned threshold)
# raw (unscaled) values are rebuilt from the Phase 1 cleaned test file
# ---------------------------------------------------------------
print()
print('========== 5b. ERROR ANALYSIS (' + winner + ', threshold ' + str(tuned_t[winner]) + ') ==========')
raw = pd.read_csv('data/processed/X_test_clean.csv', index_col=0)
print('Rows aligned with y_test:', (raw.index == y_test_series.index).all())

err = pd.DataFrame(index=raw.index)
err['EXT_SOURCE_MEAN'] = raw[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
err['AGE_YEARS'] = raw['AGE_YEARS']
err['CREDIT_INCOME_RATIO'] = raw['AMT_CREDIT'] / raw['AMT_INCOME_TOTAL']

group = np.where((y_test == 1) & (pred_tuned == 1), 'TP',
        np.where((y_test == 0) & (pred_tuned == 1), 'FP',
        np.where((y_test == 1) & (pred_tuned == 0), 'FN', 'TN')))
err['group'] = group

summary = err.groupby('group').agg(
    count=('AGE_YEARS', 'size'),
    EXT_SOURCE_MEAN=('EXT_SOURCE_MEAN', 'mean'),
    AGE_YEARS=('AGE_YEARS', 'mean'),
    CREDIT_INCOME_RATIO=('CREDIT_INCOME_RATIO', 'mean'))
summary = summary.reindex(['TP', 'FP', 'FN', 'TN'])
print(summary.round(3))
print()
print('TP = defaulters caught, FP = good clients flagged, FN = defaulters missed,')
print('TN = good clients correctly accepted.')