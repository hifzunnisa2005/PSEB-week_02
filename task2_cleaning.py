import pandas as pd
DATA_FILE = "Z-Alizadeh sani dataset.xlsx"
CLEAN_FILE = "clean_data.csv"
df = pd.read_excel(DATA_FILE)
text_columns = df.select_dtypes(include=["object", "string"]).columns
for column in text_columns:
    df[column] = df[column].astype("string").str.strip().str.title()
duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicate records removed:", duplicate_count)
numeric_columns = df.select_dtypes(include="number").columns
categorical_columns = df.select_dtypes(include=["object", "string"]).columns
for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())
for column in categorical_columns:
    if df[column].isna().any():
        mode_values = df[column].mode()
        if not mode_values.empty:
            df[column] = df[column].fillna(mode_values.iloc[0])
def find_outliers(df, column):
    """Return a boolean Series using the 1.5 * IQR rule."""
    series = df[column]
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return (series < lower_bound) | (series > upper_bound)
print("\nOutlier report:")
for column in numeric_columns:
    print(f"{column}: {int(find_outliers(df, column).sum())}")
print("\nMissing values after cleaning:", int(df.isna().sum().sum()))
print("Duplicates after cleaning:", int(df.duplicated().sum()))
df.to_csv(CLEAN_FILE, index=False)
print(f"Cleaned data saved to {CLEAN_FILE}")
