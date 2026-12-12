# Phase 4: Binary Classification Modeling
# Class imbalance (11.39 : 1) is handled with class_weight='balanced'.
# All tuning is done on the validation set. The test set is not used here.
# Run from the project root:  python src/phase4_modeling.py

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

os.makedirs('reports/figures', exist_ok=True)
os.makedirs('data/processed/models', exist_ok=True)

# ---------------------------------------------------------------
# Load the final matrices from Phase 3
# ---------------------------------------------------------------
X_train = np.load('data/processed/X_train_final.npy')
X_val = np.load('data/processed/X_val_final.npy')
y_train = pd.read_csv('data/processed/y_train.csv', index_col=0)['TARGET'].values
y_val = pd.read_csv('data/processed/y_val.csv', index_col=0)['TARGET'].values

with open('data/processed/feature_names.txt') as f:
    feature_names = [line.strip() for line in f]
name_to_idx = {}
for i in range(len(feature_names)):
    name_to_idx[feature_names[i]] = i

print('X_train:', X_train.shape, ' X_val:', X_val.shape)
print('features:', len(feature_names))

# ---------------------------------------------------------------
# 1. Diagnostic experiment: why OLS fails for a binary target
# ---------------------------------------------------------------
print()
print('========== 1. OLS DIAGNOSTIC ==========')
ols = LinearRegression()
ols.fit(X_train, y_train)
pred_val = ols.predict(X_val)
resid = y_val - pred_val

# (a) predictions outside [0, 1]
n_below = (pred_val < 0).sum()
n_above = (pred_val > 1).sum()
n_out = n_below + n_above
print('OLS predictions on X_val -> min:', round(pred_val.min(), 4),
      ' max:', round(pred_val.max(), 4))
print('Predictions < 0:', n_below, '(', round(n_below / len(pred_val) * 100, 2), '% )')
print('Predictions > 1:', n_above, '(', round(n_above / len(pred_val) * 100, 2), '% )')
print('Total outside [0, 1]:', n_out, '(', round(n_out / len(pred_val) * 100, 2), '% )')

# (b) heteroscedasticity: variance changes with p(1-p)
bins = pd.qcut(pred_val, 10, duplicates='drop')
bin_df = pd.DataFrame({'pred': pred_val, 'y': y_val, 'resid': resid, 'bin': bins})
tab = bin_df.groupby('bin', observed=True).agg(
    n=('y', 'size'),
    mean_pred=('pred', 'mean'),
    actual_default_rate=('y', 'mean'),
    resid_variance=('resid', 'var'))
tab['p_times_1_minus_p'] = tab['actual_default_rate'] * (1 - tab['actual_default_rate'])
print()
print('Residual variance by predicted-value decile (X_val):')
print(tab.round(4))
print('Ratio of largest to smallest residual variance:',
      round(tab['resid_variance'].max() / tab['resid_variance'].min(), 2))

exog = sm.add_constant(X_val)
lm_stat, lm_p, f_stat, f_p = het_breuschpagan(resid, exog)
print('Breusch-Pagan LM statistic:', round(lm_stat, 2), ' p-value:', format(lm_p, '.3e'))
print('Breusch-Pagan F statistic:', round(f_stat, 2), ' p-value:', format(f_p, '.3e'))

# (c) two-panel figure
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.hist(pred_val, bins=80, color='steelblue', edgecolor='white')
plt.axvspan(pred_val.min(), 0, color='red', alpha=0.25, label='< 0 (impossible)')
plt.axvspan(1, max(pred_val.max(), 1.01), color='orange', alpha=0.25, label='> 1 (impossible)')
plt.axvline(0, color='red', linestyle='--')
plt.axvline(1, color='orange', linestyle='--')
plt.title('OLS predicted values on validation set')
plt.xlabel('Predicted value')
plt.ylabel('Number of applicants')
plt.legend()

plt.subplot(1, 2, 2)
np.random.seed(42)
idx = np.random.choice(len(pred_val), 5000, replace=False)
plt.scatter(pred_val[idx], resid[idx], s=5, alpha=0.4, color='indianred')
plt.axhline(0, color='black', linewidth=1)
plt.title('OLS residuals vs fitted values (5000 random points)')
plt.xlabel('Fitted value')
plt.ylabel('Residual')

plt.tight_layout()
plt.savefig('reports/figures/06_ols_failure_diagnostic.png', dpi=150)
plt.close()
print('Saved reports/figures/06_ols_failure_diagnostic.png')

# ---------------------------------------------------------------
# 2a. Vanilla logistic regression (weak penalty, almost plain MLE)
# ---------------------------------------------------------------
print()
print('========== 2a. VANILLA LOGISTIC REGRESSION ==========')
vanilla = LogisticRegression(C=1e5, solver='lbfgs', max_iter=1000,
                             class_weight='balanced', random_state=42)
vanilla.fit(X_train, y_train)
vanilla_val_auc = roc_auc_score(y_val, vanilla.predict_proba(X_val)[:, 1])
vanilla_train_auc = roc_auc_score(y_train, vanilla.predict_proba(X_train)[:, 1])
print('Vanilla LR  train AUC:', round(vanilla_train_auc, 4),
      ' val AUC:', round(vanilla_val_auc, 4))
print('Coefficient L2 norm:', round(np.linalg.norm(vanilla.coef_), 4))

# outlier sensitivity: OLS vs logistic regression
print()
print('---------- OUTLIER SENSITIVITY: OLS vs VANILLA LR (X_val) ----------')
push_names = ['EXT_SOURCE_MEAN', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
              'CREDIT_INCOME_RATIO', 'AMT_CREDIT']
push_names = [n for n in push_names if n in name_to_idx]
print('Features pushed:', push_names)

rows = []
for direction in [1, -1]:
    for k in [3, 6, 10]:
        X_push = X_val.copy()
        for n in push_names:
            j = name_to_idx[n]
            sign = np.sign(ols.coef_[j])
            X_push[:, j] = direction * sign * k
        p_ols = ols.predict(X_push)
        p_lr = vanilla.predict_proba(X_push)[:, 1]
        out_pct = ((p_ols < 0) | (p_ols > 1)).mean() * 100
        label = 'towards higher' if direction == 1 else 'towards lower'
        rows.append([label, k, round(p_ols.min(), 3), round(p_ols.max(), 3),
                     round(out_pct, 2), round(p_lr.min(), 4), round(p_lr.max(), 4)])
sens = pd.DataFrame(rows, columns=['push', 'size', 'OLS_min', 'OLS_max',
                                   'OLS_pct_outside_0_1', 'LR_min', 'LR_max'])
print(sens.to_string(index=False))
print('Logistic regression probabilities always stay inside (0, 1).')

# ---------------------------------------------------------------
# 2b. L2 (Ridge) logistic regression, tune C on validation AUC
# ---------------------------------------------------------------
print()
print('========== 2b. L2 (RIDGE) LOGISTIC REGRESSION ==========')
ridge_results = []
best_ridge_auc = 0
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    print('  Fitting Ridge C =', C, '...', flush=True)
    model = LogisticRegression(C=C, solver='lbfgs', max_iter=1000,
                               class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    norm = np.linalg.norm(model.coef_)
    ridge_results.append([C, round(val_auc, 4), round(norm, 4)])
    if val_auc > best_ridge_auc:
        best_ridge_auc = val_auc
        best_ridge_C = C
        ridge = model
print(pd.DataFrame(ridge_results, columns=['C', 'val_AUC', 'coef_L2_norm']).to_string(index=False))
print('Best C for Ridge:', best_ridge_C, ' val AUC:', round(best_ridge_auc, 4))
print('L2 norm of coefficients -> Vanilla:', round(np.linalg.norm(vanilla.coef_), 4),
      ' Ridge:', round(np.linalg.norm(ridge.coef_), 4))

# shrinkage on collinear pairs
print()
print('Coefficients of collinear features (Vanilla vs Ridge):')
pairs = [('REGION_RATING_CLIENT', 'REGION_RATING_CLIENT_W_CITY'),
         ('AMT_CREDIT', 'AMT_GOODS_PRICE'),
         ('OBS_30_CNT_SOCIAL_CIRCLE', 'OBS_60_CNT_SOCIAL_CIRCLE'),
         ('DAYS_EMPLOYED_ANOM', 'FLAG_EMP_PHONE')]
for pair in pairs:
    for n in pair:
        if n in name_to_idx:
            j = name_to_idx[n]
            print(' ', n, '-> Vanilla:', round(vanilla.coef_[0][j], 4),
                  ' Ridge:', round(ridge.coef_[0][j], 4))
        else:
            print(' ', n, '-> not in the feature set (removed in Phase 3 as an exact duplicate)')
    print()

# ---------------------------------------------------------------
# 2c. L1 (Lasso) logistic regression, tune C on validation AUC
# (scikit-learn 1.10 uses l1_ratio=1.0 for L1 penalty)
# ---------------------------------------------------------------
print('========== 2c. L1 (LASSO) LOGISTIC REGRESSION ==========')
lasso_results = []
best_lasso_auc = 0
for C in [0.01, 0.1, 1.0]:
    print('  Fitting Lasso C =', C, '...', flush=True)
    model = LogisticRegression(l1_ratio=1.0, C=C, solver='liblinear', max_iter=1000,
                               class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    n_zero = (model.coef_ == 0).sum()
    lasso_results.append([C, round(val_auc, 4), n_zero, X_train.shape[1] - n_zero])
    if val_auc > best_lasso_auc:
        best_lasso_auc = val_auc
        best_lasso_C = C
        lasso = model
print(pd.DataFrame(lasso_results, columns=['C', 'val_AUC', 'zeroed_out', 'kept']).to_string(index=False))
print('Best C for Lasso:', best_lasso_C, ' val AUC:', round(best_lasso_auc, 4))

lasso_coef = lasso.coef_[0]
n_zero = (lasso_coef == 0).sum()
print('Features zeroed out:', n_zero, 'of', len(lasso_coef))
print('Features kept:', len(lasso_coef) - n_zero)

order = np.argsort(-np.abs(lasso_coef))
print()
print('Top 15 surviving predictors in Lasso (by |coefficient|):')
for j in order[:15]:
    print(' ', feature_names[j], round(lasso_coef[j], 4))

# ---------------------------------------------------------------
# 3a. Decision tree, tune max_depth on validation AUC
# ---------------------------------------------------------------
print()
print('========== 3a. DECISION TREE ==========')
tree_results = []
best_tree_auc = 0
for depth in [4, 6, 8, 10]:
    print('  Fitting Decision Tree max_depth =', depth, '...', flush=True)
    model = DecisionTreeClassifier(max_depth=depth, class_weight='balanced',
                                   random_state=42)
    model.fit(X_train, y_train)
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    tree_results.append([depth, round(train_auc, 4), round(val_auc, 4)])
    if val_auc > best_tree_auc:
        best_tree_auc = val_auc
        best_depth = depth
        tree = model
print(pd.DataFrame(tree_results, columns=['max_depth', 'train_AUC', 'val_AUC']).to_string(index=False))
print('Best max_depth:', best_depth, ' val AUC:', round(best_tree_auc, 4))

# ---------------------------------------------------------------
# 3b. Random forest, tune max_depth on validation AUC
# ---------------------------------------------------------------
print()
print('========== 3b. RANDOM FOREST ==========')
rf_results = []
best_rf_auc = 0
for depth in [8, 12]:
    print('  Fitting Random Forest max_depth =', depth, '...', flush=True)
    model = RandomForestClassifier(n_estimators=150, max_depth=depth,
                                   min_samples_leaf=20, class_weight='balanced',
                                   n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    rf_results.append([depth, round(train_auc, 4), round(val_auc, 4)])
    if val_auc > best_rf_auc:
        best_rf_auc = val_auc
        best_rf_depth = depth
        rf = model
print(pd.DataFrame(rf_results, columns=['max_depth', 'train_AUC', 'val_AUC']).to_string(index=False))
print('Best max_depth:', best_rf_depth, ' val AUC:', round(best_rf_auc, 4))

importances = rf.feature_importances_
order = np.argsort(-importances)
print()
print('Top 10 Random Forest feature importances:')
for j in order[:10]:
    print(' ', feature_names[j], round(importances[j], 4))

# ---------------------------------------------------------------
# 4. Save models and print the summary
# ---------------------------------------------------------------
joblib.dump(vanilla, 'data/processed/models/vanilla_lr.joblib')
joblib.dump(ridge, 'data/processed/models/ridge_lr.joblib')
joblib.dump(lasso, 'data/processed/models/lasso_lr.joblib')
joblib.dump(tree, 'data/processed/models/decision_tree.joblib')
joblib.dump(rf, 'data/processed/models/random_forest.joblib')

summary = pd.DataFrame({
    'Model': ['Vanilla LR', 'Ridge LR (L2)', 'Lasso LR (L1)', 'Decision Tree', 'Random Forest'],
    'Configuration': ['C=1e5, balanced',
                      'C=' + str(best_ridge_C) + ', balanced',
                      'C=' + str(best_lasso_C) + ', balanced',
                      'max_depth=' + str(best_depth) + ', balanced',
                      '150 trees, max_depth=' + str(best_rf_depth) + ', min_leaf=20, balanced'],
    'Val_ROC_AUC': [round(vanilla_val_auc, 4), round(best_ridge_auc, 4),
                    round(best_lasso_auc, 4), round(best_tree_auc, 4),
                    round(best_rf_auc, 4)]})
print()
print('========== PHASE 4 SUMMARY ==========')
print(summary.to_string(index=False))
print()
print('Saved 5 models in data/processed/models/')