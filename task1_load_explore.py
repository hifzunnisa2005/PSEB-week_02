import pandas as pd
DATA_FILE = "Z-Alizadeh sani dataset.xlsx"
df = pd.read_excel(DATA_FILE)
print("First 5 rows:")
print(df.head())
print("\nLast 5 rows:")
print(df.tail())
print("\nShape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())
print("\nData types:")
print(df.dtypes)
def column_report(df):
    """Return type, missing count, and unique count for every column."""
    report = {}
    for column in df.columns:
        report[column] = (
            str(df[column].dtype),
            int(df[column].isna().sum()),
            int(df[column].nunique(dropna=False)),
        )
    return report
report = column_report(df)
print("\nColumn report:")
for column, details in report.items():
    print(f"{column}: {details}")
# Suitable columns are selected from the data types in the DataFrame.
numeric_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
print("\nNumeric columns:", numeric_columns)
print("Categorical columns:", categorical_columns)
print("\nDescribe():")
print(df.describe())