# Phase 3: Feature Engineering, Encoding and Scaling
# Class imbalance (11.39 : 1) is NOT handled here. It will be handled in
# Phase 4 with class_weight='balanced' and in Phase 5 with threshold tuning.
# Everything that learns from data (medians, frequencies, scaler, encoder)
# is fitted on X_train only.
# Run from the project root:  python src/phase3_features.py

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# ---------------------------------------------------------------
# Load the cleaned splits from Phase 1
# ---------------------------------------------------------------
X_train = pd.read_csv('data/processed/X_train_clean.csv', index_col=0)
X_val = pd.read_csv('data/processed/X_val_clean.csv', index_col=0)
X_test = pd.read_csv('data/processed/X_test_clean.csv', index_col=0)
app_test = pd.read_csv('data/processed/app_test_clean.csv', index_col=0)
y_train = pd.read_csv('data/processed/y_train.csv', index_col=0)['TARGET']

print('X_train:', X_train.shape, ' X_val:', X_val.shape,
      ' X_test:', X_test.shape, ' app_test:', app_test.shape)

# ---------------------------------------------------------------
# Step 1: domain features (same formulas for all four sets)
# ---------------------------------------------------------------
def make_features(df):
    df = df.copy()
    # how big is the loan compared to yearly income
    df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    # yearly repayment burden compared to income
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    # annuity per unit of credit (a higher value means a shorter loan term)
    df['CREDIT_TERM'] = df['AMT_ANNUITY'] / df['AMT_CREDIT']
    # how much of the loan is covered by the price of the goods
    df['GOODS_PRICE_RATIO'] = df['AMT_GOODS_PRICE'] / df['AMT_CREDIT']
    # share of life spent in the current job
    df['EMPLOYED_AGE_RATIO'] = df['YEARS_EMPLOYED'] / df['AGE_YEARS']
    # average of the three external scores
    df['EXT_SOURCE_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
    # income share of each family member
    df['INCOME_PER_FAMILY_MEMBER'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
    return df

new_cols = ['CREDIT_INCOME_RATIO', 'ANNUITY_INCOME_RATIO', 'CREDIT_TERM',
            'GOODS_PRICE_RATIO', 'EMPLOYED_AGE_RATIO', 'EXT_SOURCE_MEAN',
            'INCOME_PER_FAMILY_MEMBER']

X_train = make_features(X_train)
X_val = make_features(X_val)
X_test = make_features(X_test)
app_test = make_features(app_test)

# safe division: a zero denominator gives inf or NaN, so replace them with
# the median of that feature computed on X_train
print()
print('========== 1. NEW FEATURES ==========')
for name in new_cols:
    X_train[name] = X_train[name].replace([np.inf, -np.inf], np.nan)
    n_bad = X_train[name].isnull().sum()
    train_median = X_train[name].median()
    print(name, '-> bad values in X_train:', n_bad, ' train median:', round(train_median, 4))
    X_train[name] = X_train[name].fillna(train_median)
    X_val[name] = X_val[name].replace([np.inf, -np.inf], np.nan).fillna(train_median)
    X_test[name] = X_test[name].replace([np.inf, -np.inf], np.nan).fillna(train_median)
    app_test[name] = app_test[name].replace([np.inf, -np.inf], np.nan).fillna(train_median)

# correlation of each new feature with TARGET (X_train only)
print()
print('Correlation with TARGET (X_train), new features:')
new_corr = X_train[new_cols].corrwith(y_train)
print(new_corr.sort_values(key=abs, ascending=False).round(4))

# raw columns used to build them, for comparison
raw_cols = ['AMT_CREDIT', 'AMT_INCOME_TOTAL', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
            'YEARS_EMPLOYED', 'AGE_YEARS', 'CNT_FAM_MEMBERS',
            'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
print()
print('Correlation with TARGET (X_train), raw columns for comparison:')
print(X_train[raw_cols].corrwith(y_train).round(4))

# ---------------------------------------------------------------
# Step 2: remove constant columns and exact duplicate columns
# (found on X_train only, then dropped from all four sets)
# ---------------------------------------------------------------
print()
print('========== 2. REDUNDANT COLUMNS ==========')
num_train = X_train.select_dtypes(include=[np.number])

# columns with a single value carry no information
const_cols = [c for c in num_train.columns if num_train[c].nunique() == 1]
print('Constant columns in X_train:', const_cols)

corr = num_train.drop(columns=const_cols).corr()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
exact = upper[upper.abs() >= 0.9999]
print('Column pairs with |r| >= 0.9999:', len(exact))

# for each pair drop one column, but never drop DAYS_EMPLOYED_ANOM
drop_dup = []
for pair, r in exact.items():
    a = pair[0]
    b = pair[1]
    if a in drop_dup or b in drop_dup:
        continue
    if b == 'DAYS_EMPLOYED_ANOM':
        drop_dup.append(a)
    else:
        drop_dup.append(b)

flag_dropped = [c for c in drop_dup if c.endswith('_IS_MISSING')]
other_dropped = [c for c in drop_dup if not c.endswith('_IS_MISSING')]
print('Duplicate _IS_MISSING flags removed:', len(flag_dropped))
print('Other duplicate columns removed:', other_dropped)

drop_all = const_cols + drop_dup
X_train = X_train.drop(columns=drop_all)
X_val = X_val.drop(columns=drop_all)
X_test = X_test.drop(columns=drop_all)
app_test = app_test.drop(columns=drop_all)
print('Total columns removed:', len(drop_all), ' X_train now:', X_train.shape)

# ---------------------------------------------------------------
# Step 3a: inspect categorical columns
# ---------------------------------------------------------------
print()
print('========== 3. ENCODING AND SCALING ==========')
cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
print('Categorical columns and number of categories (X_train):')
for c in cat_cols:
    print(' ', c, X_train[c].nunique())

# more than 30 categories = high cardinality
high_card = [c for c in cat_cols if X_train[c].nunique() > 30]
low_card = [c for c in cat_cols if X_train[c].nunique() <= 30]
print('High-cardinality:', high_card)
print('Low-cardinality (one-hot):', len(low_card), 'columns')

# ---------------------------------------------------------------
# Step 3b: frequency encoding for high-cardinality columns
# frequencies come from X_train only, unseen categories get 0
# ---------------------------------------------------------------
for c in high_card:
    freq = X_train[c].value_counts(normalize=True)
    new_name = c + '_FREQ'
    X_train[new_name] = X_train[c].map(freq).fillna(0)
    X_val[new_name] = X_val[c].map(freq).fillna(0)
    X_test[new_name] = X_test[c].map(freq).fillna(0)
    app_test[new_name] = app_test[c].map(freq).fillna(0)
    print(c, 'frequency encoded -> top 3 frequencies:',
          freq.head(3).round(4).to_dict())
    X_train = X_train.drop(columns=c)
    X_val = X_val.drop(columns=c)
    X_test = X_test.drop(columns=c)
    app_test = app_test.drop(columns=c)

# ---------------------------------------------------------------
# Step 3c: group the columns for the ColumnTransformer
# binary 0/1 columns (flags) are passed through unscaled so their
# coefficients stay easy to read as odds ratios in Phase 5
# ---------------------------------------------------------------
num_all = X_train.select_dtypes(include=[np.number]).columns.tolist()
bin_cols = [c for c in num_all if X_train[c].nunique() == 2]
num_cols = [c for c in num_all if c not in bin_cols]
print()
print('Numeric columns to scale (RobustScaler):', len(num_cols))
print('Binary columns passed through:', len(bin_cols))
print('Categorical columns to one-hot encode:', len(low_card))

ct = ColumnTransformer(
    transformers=[
        ('num', RobustScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), low_card),
        ('bin', 'passthrough', bin_cols)
    ],
    remainder='drop')

# fit on X_train only, then transform the other sets
X_train_final = ct.fit_transform(X_train)
X_val_final = ct.transform(X_val)
X_test_final = ct.transform(X_test)
app_test_final = ct.transform(app_test)

# clean the feature names (remove the 'num__', 'cat__', 'bin__' prefix)
feature_names = [n.split('__', 1)[1] for n in ct.get_feature_names_out()]

# ---------------------------------------------------------------
# Step 4: checks and saving
# ---------------------------------------------------------------
print()
print('========== 4. FINAL MATRICES ==========')
print('X_train_final:', X_train_final.shape)
print('X_val_final:', X_val_final.shape)
print('X_test_final:', X_test_final.shape)
print('app_test_final:', app_test_final.shape)
print('Number of features:', len(feature_names))

all_sets = {'train': X_train_final, 'val': X_val_final,
            'test': X_test_final, 'app_test': app_test_final}
for name in all_sets:
    print(name, '-> NaNs:', np.isnan(all_sets[name]).sum(),
          ' Infs:', np.isinf(all_sets[name]).sum())

n_onehot = X_train_final.shape[1] - len(num_cols) - len(bin_cols)
print('Feature count check:', len(num_cols), 'scaled +', n_onehot,
      'one-hot +', len(bin_cols), 'binary =', X_train_final.shape[1])

np.save('data/processed/X_train_final.npy', X_train_final)
np.save('data/processed/X_val_final.npy', X_val_final)
np.save('data/processed/X_test_final.npy', X_test_final)
np.save('data/processed/app_test_final.npy', app_test_final)

with open('data/processed/feature_names.txt', 'w') as f:
    for name in feature_names:
        f.write(name + '\n')

print()
print('Saved X_train_final, X_val_final, X_test_final, app_test_final (.npy)')
print('Saved feature_names.txt in data/processed/')