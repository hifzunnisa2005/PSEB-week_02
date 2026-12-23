import pandas as pd
df = pd.read_excel('Z-Alizadeh sani dataset.xlsx')
print(df.shape)
print(df.describe() )
print(df.isnull().sum())
print(df.isnull())
print(df.columns)


