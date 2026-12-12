# Phase 2: EDA and Statistical Testing
# Uses ONLY the cleaned training data (val/test are not touched).
# Run from the project root:  python src/phase2_eda.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

os.makedirs('reports/figures', exist_ok=True)
sns.set_style('whitegrid')

# load cleaned train data
X = pd.read_csv('data/processed/X_train_clean.csv', index_col=0)
y = pd.read_csv('data/processed/y_train.csv', index_col=0)['TARGET']
print('X_train shape:', X.shape, ' y_train shape:', y.shape)
print('index matches:', (X.index == y.index).all())

# one dataframe with the target, used for plots
df = X.copy()
df['TARGET'] = y

# ---------------------------------------------------------------
# 1. Target imbalance
# ---------------------------------------------------------------
n_total = len(y)
n0 = (y == 0).sum()
n1 = (y == 1).sum()
print()
print('========== 1. TARGET IMBALANCE ==========')
print('Class 0 (repaid):', n0, ' ', round(n0 / n_total * 100, 2), '%')
print('Class 1 (default):', n1, ' ', round(n1 / n_total * 100, 2), '%')
print('Imbalance ratio (0 : 1) = ', round(n0 / n1, 2), ': 1')

# accuracy = (TP + TN) / N
# a model that predicts 0 for everyone has TP = 0, TN = n0
base_acc = n0 / n_total
print('Accuracy of "always predict 0":', round(base_acc * 100, 2), '%')
print('Recall for class 1 of that model: 0.0 (it catches no defaulters)')

# a useful model: catches 50% of defaulters, wrongly flags 10% of good clients
tp = 0.5 * n1
tn = 0.9 * n0
useful_acc = (tp + tn) / n_total
print('Accuracy of a model with recall 0.50 and 10% false alarms:',
      round(useful_acc * 100, 2), '%')
print('So the useless model has HIGHER accuracy than the useful one.')

counts = y.value_counts().sort_index()
plt.figure(figsize=(6, 5))
bars = plt.bar(['0 (repaid)', '1 (default)'], counts.values,
               color=['steelblue', 'indianred'])
for i in range(2):
    plt.text(i, counts.values[i], str(counts.values[i]) + '\n(' +
             str(round(counts.values[i] / n_total * 100, 2)) + '%)',
             ha='center', va='bottom')
plt.ylim(0, counts.max() * 1.15)
plt.title('TARGET class distribution (train)')
plt.ylabel('Number of applicants')
plt.tight_layout()
plt.savefig('reports/figures/01_target_distribution.png', dpi=150)
plt.close()

# ---------------------------------------------------------------
# 2a. Continuous features: KDE by TARGET + statistical tests 
# 3  Imputed values would create fake spikes, so rows that were
# 4 imputed (flag = 1) are left out of these plots and tests.
# ---------------------------------------------------------------
print()
print('========== 2a. CONTINUOUS FEATURES ==========')
features = ['EXT_SOURCE_2', 'EXT_SOURCE_3', 'AGE_YEARS',
            'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'YEARS_EMPLOYED']

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for i in range(len(features)):
    col = features[i]

    # choose rows that hold real (not imputed) values
    rows = pd.Series(True, index=df.index)
    if col == 'EXT_SOURCE_3':
        rows = df['EXT_SOURCE_3_IS_MISSING'] == 0
    if col == 'YEARS_EMPLOYED':
        rows = df['DAYS_EMPLOYED_ANOM'] == 0
    sub = df.loc[rows, [col, 'TARGET']]

    sns.kdeplot(data=sub, x=col, hue='TARGET', common_norm=False,
                fill=True, palette={0: 'steelblue', 1: 'indianred'},
                ax=axes[i])
    axes[i].set_title(col)

    # Mann-Whitney U test (no normality assumption)
    g0 = sub.loc[sub['TARGET'] == 0, col]
    g1 = sub.loc[sub['TARGET'] == 1, col]
    u_stat, p_mw = stats.mannwhitneyu(g0, g1, alternative='two-sided')
    t_stat, p_t = stats.ttest_ind(g0, g1, equal_var=False)

    print()
    print(col, '(rows used:', len(sub), ')')
    print('  mean   TARGET=0:', round(g0.mean(), 4), ' TARGET=1:', round(g1.mean(), 4))
    print('  median TARGET=0:', round(g0.median(), 4), ' TARGET=1:', round(g1.median(), 4))
    print('  Mann-Whitney U p-value:', format(p_mw, '.3e'))
    print('  Welch t-test p-value  :', format(p_t, '.3e'))

plt.suptitle('Distributions by TARGET (0 = repaid, 1 = default)')
plt.tight_layout()
plt.savefig('reports/figures/02_continuous_kde.png', dpi=150)
plt.close()

# ---------------------------------------------------------------
# 2b. Categorical features: default rate with sample counts
# ---------------------------------------------------------------
print()
print('========== 2b. CATEGORICAL DEFAULT RATES ==========')
cat_features = ['CODE_GENDER', 'NAME_EDUCATION_TYPE', 'NAME_INCOME_TYPE',
                'OCCUPATION_TYPE', 'NAME_FAMILY_STATUS']
overall_rate = y.mean() * 100
print('Overall default rate:', round(overall_rate, 2), '%')

fig, axes = plt.subplots(3, 2, figsize=(16, 15))
axes = axes.flatten()

for i in range(len(cat_features)):
    col = cat_features[i]
    values = df[col].astype(str)

    # OCCUPATION_TYPE was imputed, show those rows as their own group
    if col == 'OCCUPATION_TYPE':
        values = values.where(df['OCCUPATION_TYPE_IS_MISSING'] == 0, 'Missing')

    table = pd.DataFrame({'group': values, 'TARGET': df['TARGET']})
    summary = table.groupby('group')['TARGET'].agg(['count', 'sum', 'mean'])
    summary.columns = ['n_applicants', 'n_defaults', 'default_rate']
    summary['default_rate'] = summary['default_rate'] * 100
    summary = summary.sort_values('default_rate')

    print()
    print(col)
    print(summary.round(2))

    # chi-square test of independence between the category and TARGET
    contingency = pd.crosstab(table['group'], table['TARGET'])
    chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
    print('  chi-square =', round(chi2, 2), ' dof =', dof,
          ' p-value =', format(p_chi, '.3e'))

    ax = axes[i]
    ax.barh(summary.index, summary['default_rate'], color='indianred')
    ax.axvline(overall_rate, color='black', linestyle='--', label='overall rate')
    for j in range(len(summary)):
        ax.text(summary['default_rate'].iloc[j],
                j,
                ' ' + str(round(summary['default_rate'].iloc[j], 2)) + '%  (n=' +
                str(summary['n_applicants'].iloc[j]) + ')',
                va='center', fontsize=8)
    ax.set_xlim(0, summary['default_rate'].max() * 1.35)
    ax.set_title('Default rate by ' + col)
    ax.set_xlabel('Default rate (%)')
    ax.legend(loc='lower right')

axes[5].axis('off')
plt.tight_layout()
plt.savefig('reports/figures/03_categorical_default_rates.png', dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. Correlation and multicollinearity
# ---------------------------------------------------------------


print()
print('================ 3. CORRELATION AUDIT =================')
num = X.select_dtypes(include=[np.number])
print('Numeric columns used:', num.shape[1])

corr_target = num.corrwith(y).dropna().sort_values()
print()
print('Top 15 POSITIVE correlations with TARGET:')
print(corr_target.tail(15).iloc[::-1].round(4))
print()
print('Top 15 NEGATIVE correlations with TARGET:')
print(corr_target.head(15).round(4))

# multicollinearity among the strongest predictors
top_features = corr_target.abs().sort_values(ascending=False).head(15).index.tolist()
corr_top = num[top_features].corr()
print()
print('Top 15 predictors by |correlation| with TARGET:')
print(top_features)

# pairs of top predictors that are strongly correlated with each other
pairs_top = corr_top.where(np.triu(np.ones(corr_top.shape), k=1).astype(bool)).stack()
pairs_top = pairs_top[pairs_top.abs() > 0.7].sort_values(key=abs, ascending=False)
print()
print('Pairs among the top 15 predictors with |r| > 0.7:')
print(pairs_top.round(3))

# strongly correlated pairs across ALL numeric columns
corr_all = num.corr()
pairs_all = corr_all.where(np.triu(np.ones(corr_all.shape), k=1).astype(bool)).stack()
high = pairs_all[pairs_all.abs() > 0.9].sort_values(key=abs, ascending=False)
print()
print('Number of numeric column pairs with |r| > 0.9:', len(high))
print('Top 25 of these pairs:')
print(high.head(25).round(3))

# heatmap of the top predictors and TARGET
heat_cols = top_features + ['TARGET']
heat_df = num[top_features].copy()
heat_df['TARGET'] = y
plt.figure(figsize=(12, 10))
sns.heatmap(heat_df[heat_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, annot_kws={'size': 7})
plt.title('Correlation heatmap: top 15 predictors and TARGET (train)')
plt.tight_layout()
plt.savefig('reports/figures/04_correlation_heatmap.png', dpi=150)
plt.close()

# bar chart of the top positive and negative correlations
top_corr = pd.concat([corr_target.head(15), corr_target.tail(15)])
plt.figure(figsize=(9, 9))
colors = ['steelblue' if v < 0 else 'indianred' for v in top_corr.values]
plt.barh(top_corr.index, top_corr.values, color=colors)
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Top 15 positive and negative correlations with TARGET')
plt.xlabel('Pearson correlation')
plt.tight_layout()
plt.savefig('reports/figures/05_top_correlations.png', dpi=150)
plt.close()

print()
print('Saved 5 figures in reports/figures/')