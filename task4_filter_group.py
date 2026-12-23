import pandas as pd
import numpy as np
df = pd.read_csv("clean_data.csv")
df["Calculated BMI"] = df["Weight"] / (df["Length"] / 100) ** 2
df["EF Label"] = np.where(df["EF-TTE"] >= 50, "High EF", "Low EF")
filtered = df[(df["Age"] >= 60) & (df["Cath"].str.lower() == "cad")].copy()
filtered = filtered.sort_values(["EF-TTE", "Age"], ascending=[False, True])
print("Records age >= 60 and catheterization = Cad:")
print(filtered[["Age", "Sex", "EF-TTE", "Cath", "Calculated BMI"]].head(10))
print("Filtered record count:", len(filtered))
sex_group = df.groupby("Sex")["EF-TTE"].agg(["count", "mean", "max"])
print("\nEF-TTE grouped by Sex:")
print(sex_group)
answer1 = df.groupby("Cath")["EF-TTE"].mean()
print("\nQuestion 1 - Average EF-TTE by Cath:")
print(answer1)
answer2 = df[df["HTN"] == 1].groupby("Sex").size()
print("\nQuestion 2 - Hypertensive patient count by Sex:")
print(answer2)
