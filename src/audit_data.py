import pandas as pd
import numpy as np

train = pd.read_csv("data/application_train.csv")
test = pd.read_csv("data/application_test.csv")

print("=== 1. SHAPES & DUPLICATES ===")
print("application_train shape:", train.shape)
print("application_test shape:", test.shape)
print("Train duplicate rows:", train.duplicated().sum())
print("Train duplicate SK_ID_CURR:", train["SK_ID_CURR"].duplicated().sum())
print("Test duplicate SK_ID_CURR:", test["SK_ID_CURR"].duplicated().sum())

print("\n=== 2. COLUMN DIFFERENCES ===")
print("In train but not test:", set(train.columns) - set(test.columns))
print("In test but not train:", set(test.columns) - set(train.columns))

print("\n=== 3. TARGET DISTRIBUTION ===")
print(train["TARGET"].value_counts(dropna=False))
print((train["TARGET"].value_counts(normalize=True) * 100).round(2))

print("\n=== 4. TOP 20 MISSING COLUMNS (TRAIN %) ===")
missing_pct = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False)
print(missing_pct.head(20).round(2))

print("\n=== 5. KNOWN ANOMALIES & TRAP CHECK ===")
print("DAYS_EMPLOYED == 365243 (train):", (train["DAYS_EMPLOYED"] == 365243).sum())
print("DAYS_EMPLOYED > 0 (train):", (train["DAYS_EMPLOYED"] > 0).sum())
print("DAYS_BIRTH > 0 (train):", (train["DAYS_BIRTH"] > 0).sum())
print("DAYS_ID_PUBLISH > 0 (train):", (train["DAYS_ID_PUBLISH"] > 0).sum())
print("CODE_GENDER value counts:\n", train["CODE_GENDER"].value_counts(dropna=False))
print("\nAMT_INCOME_TOTAL summary:\n", train["AMT_INCOME_TOTAL"].describe())
print("\nAMT_CREDIT summary:\n", train["AMT_CREDIT"].describe())

print("\n=== 6. CHECK FOR OTHER SENTINEL NUMBERS ===")
num_cols = train.select_dtypes(include=[np.number]).columns
for col in num_cols:
    for val in [-999, -9999, 999999, 9999999]:
        cnt = (train[col] == val).sum()
        if cnt > 0:
            print(f"Column {col} has {cnt} rows equal to {val}")