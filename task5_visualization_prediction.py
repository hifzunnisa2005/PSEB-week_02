import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
df = pd.read_csv("clean_data.csv")
target = "EF-TTE"
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
df.groupby("Cath")[target].mean().plot(kind="bar", ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title("Mean EF-TTE by Catheterization Result")
axes[0, 0].set_xlabel("Catheterization Result")
axes[0, 0].set_ylabel("Mean EF-TTE")
axes[0, 1].hist(df[target].dropna(), bins=15, color="orange", edgecolor="black")
axes[0, 1].set_title("EF-TTE Distribution")
axes[0, 1].set_xlabel("EF-TTE")
axes[0, 1].set_ylabel("Frequency")
axes[1, 0].scatter(df["Age"], df[target], alpha=0.6, color="green")
axes[1, 0].set_title("Age vs EF-TTE")
axes[1, 0].set_xlabel("Age")
axes[1, 0].set_ylabel("EF-TTE")
df.boxplot(column=target, by="Sex", ax=axes[1, 1])
axes[1, 1].set_title("EF-TTE by Sex")
axes[1, 1].set_xlabel("Sex")
axes[1, 1].set_ylabel("EF-TTE")
fig.suptitle("")
plt.tight_layout()
plt.savefig("task5_visualizations.png")
plt.show()
# Interpretation: CAD and normal groups have clearly comparable or different mean EF-TTE values.
print("Bar chart interpretation: The chart compares average EF-TTE between catheterization outcomes.")
# Interpretation: the histogram shows how concentrated or spread out EF-TTE values are.
print("Histogram interpretation: EF-TTE has a single-bounded distribution with most values in a central range.")
# Interpretation: the scatter plot reveals whether EF-TTE tends to change with age.
print("Scatter interpretation: The plot indicates the strength and direction of the Age-EF-TTE relationship.")
# Interpretation: the box plot compares median and spread of EF-TTE by sex.
print("Box plot interpretation: The plot compares EF-TTE median, spread, and outliers across sexes.")
X_one = df[["Age"]]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X_one, y, test_size=0.2, random_state=42
)
model_one = LinearRegression()
model_one.fit(X_train, y_train)
pred_one = model_one.predict(X_test)
one_mae = mean_absolute_error(y_test, pred_one)
one_rmse = np.sqrt(mean_squared_error(y_test, pred_one))
features_two = ["Age", "BMI", "FBS", "HDL"]
X_two = df[features_two]
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_two, y, test_size=0.2, random_state=42
)
model_two = LinearRegression()
model_two.fit(X_train2, y_train2)
pred_two = model_two.predict(X_test2)
two_mae = mean_absolute_error(y_test2, pred_two)
two_rmse = np.sqrt(mean_squared_error(y_test2, pred_two))
print("\nModel comparison:")
print(f"One-feature model (Age): MAE={one_mae:.4f}, RMSE={one_rmse:.4f}")
print(f"Multi-feature model ({', '.join(features_two)}): MAE={two_mae:.4f}, RMSE={two_rmse:.4f}")
new_record = pd.DataFrame(
    {"Age": [60], "BMI": [27.0], "FBS": [100], "HDL": [45.0]}
)
prediction_one = model_one.predict(new_record[["Age"]])[0]
prediction_two = model_two.predict(new_record[features_two])[0]
print("\nNew-record prediction:")
print(f"Age-only model: {prediction_one:.4f}")
print(f"Multi-feature model: {prediction_two:.4f}")
if two_mae < one_mae and two_rmse < one_rmse:
    print("The multi-feature model is expected to be better because it uses more clinically relevant numeric inputs.")
else:
    print("The Age-only model is competitive or better, so added features do not improve test-set accuracy enough.")
