# Phase 1: Data Cleaning (Home Credit Default Risk)
# Run from the project root:  python src/phase1_cleaning.py

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# ---------------------------------------------------------------
# Step 1: load the data and check shapes
# ---------------------------------------------------------------
train = pd.read_csv('data/application_train.csv')
app_test = pd.read_csv('data/application_test.csv')

print('application_train shape:', train.shape)
print('application_test shape:', app_test.shape)
print('train matches (307511, 122):', train.shape == (307511, 122))
print('test matches (48744, 121):', app_test.shape == (48744, 121))

# check the test file for the same anomalies we found in train
print('test DAYS_EMPLOYED == 365243:', (app_test['DAYS_EMPLOYED'] == 365243).sum())
print('test CODE_GENDER == XNA:', (app_test['CODE_GENDER'] == 'XNA').sum())
print('train DAYS_EMPLOYED == 365243:', (train['DAYS_EMPLOYED'] == 365243).sum())
print('train CODE_GENDER == XNA:', (train['CODE_GENDER'] == 'XNA').sum())

# use the loan id as the index so it is not treated as a feature
train = train.set_index('SK_ID_CURR')
app_test = app_test.set_index('SK_ID_CURR')

# ---------------------------------------------------------------
# Step 2: stratified 70 / 15 / 15 split BEFORE fitting anything
# ---------------------------------------------------------------
y = train['TARGET']
X = train.drop(columns='TARGET')

# first split: 70% train, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)

# second split: half of the 30% to validation, half to test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

print()
print('X_train:', X_train.shape, ' default rate:', round(y_train.mean() * 100, 2), '%')
print('X_val  :', X_val.shape, ' default rate:', round(y_val.mean() * 100, 2), '%')
print('X_test :', X_test.shape, ' default rate:', round(y_test.mean() * 100, 2), '%')

# ---------------------------------------------------------------
# Step 3: anomalies and day columns
# These are fixed row by row (no statistics learned from data),
# so it is safe to apply them to every set the same way.
# ---------------------------------------------------------------
def fix_anomalies(df):
    df = df.copy()

    # flag the 365243 sentinel, then replace it with NaN
    df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
    df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)

    # XNA in CODE_GENDER is not a real category, make it NaN
    # (it will be filled with the most frequent value later)
    df['CODE_GENDER'] = df['CODE_GENDER'].replace('XNA', np.nan)

    # negative day counts -> positive years
    df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365
    df['YEARS_EMPLOYED'] = -df['DAYS_EMPLOYED'] / 365
    df['YEARS_ID_PUBLISH'] = -df['DAYS_ID_PUBLISH'] / 365
    df['YEARS_REGISTERED'] = -df['DAYS_REGISTRATION'] / 365
    df = df.drop(columns=['DAYS_BIRTH', 'DAYS_EMPLOYED',
                          'DAYS_ID_PUBLISH', 'DAYS_REGISTRATION'])

    # phone change is kept in days but made positive
    df['DAYS_LAST_PHONE_CHANGE'] = -df['DAYS_LAST_PHONE_CHANGE']
    return df

# look at rare categories in X_train before fixing (XNA etc.)
print()
print('CODE_GENDER counts in X_train:')
print(X_train['CODE_GENDER'].value_counts())
print('XNA counts per categorical column in X_train:')
for col in X_train.select_dtypes(exclude=[np.number]).columns:
    n_xna = (X_train[col] == 'XNA').sum()
    if n_xna > 0:
        print(' ', col, n_xna)
# note: ORGANIZATION_TYPE also has an 'XNA' group (these are the pensioners
# with the 365243 value). It is a real group of people, so we keep it as
# its own category and deal with it in the encoding step (Phase 3).

X_train = fix_anomalies(X_train)
X_val = fix_anomalies(X_val)
X_test = fix_anomalies(X_test)
app_test = fix_anomalies(app_test)

print()
print('DAYS_EMPLOYED_ANOM count in X_train:', X_train['DAYS_EMPLOYED_ANOM'].sum())
print('AGE_YEARS range in X_train:',
      round(X_train['AGE_YEARS'].min(), 1), 'to', round(X_train['AGE_YEARS'].max(), 1))

# ---------------------------------------------------------------
# Step 4: missing value audit (X_train only)
# ---------------------------------------------------------------
miss_pct = (X_train.isnull().mean() * 100).sort_values(ascending=False)
print()
print('Columns with any missing values in X_train:', (miss_pct > 0).sum())
print('Top 25 missing percentages in X_train:')
print(miss_pct.head(25).round(2))

car_no = X_train['FLAG_OWN_CAR'] == 'N'
print()
print('OWN_CAR_AGE missing when FLAG_OWN_CAR == N (%):',
      round(X_train.loc[car_no, 'OWN_CAR_AGE'].isnull().mean() * 100, 2))
print('OWN_CAR_AGE missing when FLAG_OWN_CAR == Y (%):',
      round(X_train.loc[~car_no, 'OWN_CAR_AGE'].isnull().mean() * 100, 2))

pension = X_train['DAYS_EMPLOYED_ANOM'] == 1
print('OCCUPATION_TYPE missing when DAYS_EMPLOYED_ANOM == 1 (%):',
      round(X_train.loc[pension, 'OCCUPATION_TYPE'].isnull().mean() * 100, 2))
print('OCCUPATION_TYPE missing when DAYS_EMPLOYED_ANOM == 0 (%):',
      round(X_train.loc[~pension, 'OCCUPATION_TYPE'].isnull().mean() * 100, 2))

# drop columns with more than 60% missing (decided from X_train only)
drop_cols = miss_pct[miss_pct > 60].index.tolist()
print()
print('Columns dropped (>60% missing):', len(drop_cols))
print(drop_cols)

# columns with at least 10% missing that stay get a missingness flag
remaining_miss = X_train.drop(columns=drop_cols).isnull().mean() * 100
flag_cols = remaining_miss[remaining_miss >= 10].index.tolist()
flag_cols = [c for c in flag_cols if c != 'YEARS_EMPLOYED']
print()
print('Columns getting an _IS_MISSING flag:', len(flag_cols))
print(flag_cols)

# apply the same drop and the same flags to all four sets
sets = {'train': X_train, 'val': X_val, 'test': X_test, 'app_test': app_test}
for name in sets:
    df = sets[name].drop(columns=drop_cols)
    for col in flag_cols:
        df[col + '_IS_MISSING'] = df[col].isnull().astype(int)
    sets[name] = df

# ---------------------------------------------------------------
# Step 5: outliers in AMT_INCOME_TOTAL and AMT_CREDIT (bounds from train)
# ---------------------------------------------------------------
print()
caps = {}
for col in ['AMT_INCOME_TOTAL', 'AMT_CREDIT']:
    q1 = sets['train'][col].quantile(0.25)
    q3 = sets['train'][col].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    p99 = sets['train'][col].quantile(0.99)
    n_out = (sets['train'][col] > upper_fence).sum()
    print(col, '-> Q1:', q1, 'Q3:', q3, 'IQR upper fence:', upper_fence)
    print('   rows above IQR fence:', n_out,
          '(', round(n_out / len(sets['train']) * 100, 2), '% )')
    print('   99th percentile:', p99, ' max before cap:', sets['train'][col].max())
    caps[col] = p99

# cap the upper tail using the train 99th percentile, then make log versions
for name in sets:
    df = sets[name]
    for col in caps:
        df[col] = df[col].clip(upper=caps[col])
        df[col + '_LOG'] = np.log1p(df[col])
    sets[name] = df

print()
print('AMT_INCOME_TOTAL max after cap (train):', sets['train']['AMT_INCOME_TOTAL'].max())
print('AMT_CREDIT max after cap (train):', sets['train']['AMT_CREDIT'].max())

# ---------------------------------------------------------------
# Step 6: median / mode imputation (fit on train only)
# ---------------------------------------------------------------
train_df = sets['train']
num_cols = train_df.select_dtypes(include=[np.number]).columns
cat_cols = train_df.select_dtypes(exclude=[np.number]).columns

num_missing = [c for c in num_cols if train_df[c].isnull().any()]
cat_missing = [c for c in cat_cols if train_df[c].isnull().any()]
print()
print('numeric columns to impute (median):', len(num_missing))
print('categorical columns to impute (mode):', len(cat_missing))

nulls_before = sets['train'].isnull().sum().sum()

num_imputer = SimpleImputer(strategy='median')
num_imputer.fit(sets['train'][num_missing])

cat_imputer = SimpleImputer(strategy='most_frequent')
cat_imputer.fit(sets['train'][cat_missing])

for name in sets:
    df = sets[name].copy()
    df[num_missing] = num_imputer.transform(df[num_missing])
    df[cat_missing] = cat_imputer.transform(df[cat_missing])
    sets[name] = df

# ---------------------------------------------------------------
# Step 7: summary and save
# ---------------------------------------------------------------
print()
print('========== PHASE 1 SUMMARY ==========')
print('Nulls in train before imputation:', nulls_before)
for name in sets:
    print(name, 'shape:', sets[name].shape,
          ' remaining nulls:', sets[name].isnull().sum().sum())
print('y_train:', y_train.shape, ' y_val:', y_val.shape, ' y_test:', y_test.shape)
print('Same columns in train/val/test:',
      list(sets['train'].columns) == list(sets['val'].columns) ==
      list(sets['test'].columns))
print('Total columns after cleaning:', sets['train'].shape[1])

os.makedirs('data/processed', exist_ok=True)
sets['train'].to_csv('data/processed/X_train_clean.csv')
sets['val'].to_csv('data/processed/X_val_clean.csv')
sets['test'].to_csv('data/processed/X_test_clean.csv')
sets['app_test'].to_csv('data/processed/app_test_clean.csv')
y_train.to_csv('data/processed/y_train.csv')
y_val.to_csv('data/processed/y_val.csv')
y_test.to_csv('data/processed/y_test.csv')
print('Saved cleaned files in data/processed/')