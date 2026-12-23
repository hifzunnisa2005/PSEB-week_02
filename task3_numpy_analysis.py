import numpy as np
import pandas as pd
df = pd.read_csv("clean_data.csv")
selected = ["Age", "Weight", "EF-TTE"]
values = df[selected].to_numpy(dtype=float)
means = values.mean(axis=0)
medians = np.median(values, axis=0)
stds = values.std(axis=0)
print("NumPy column statistics:")
for name, mean, median, std in zip(selected, means, medians, stds):
    print(f"{name}: mean={mean:.4f}, median={median:.4f}, std={std:.4f}")
minimum = values.min(axis=0)
maximum = values.max(axis=0)
ranges = maximum - minimum
scaled = np.divide(
    values - minimum,
    ranges,
    out=np.zeros_like(values),
    where=ranges != 0,
)
weights = np.array([0.35, 0.25, 0.40])
weighted_score = scaled @ weights
result = df.copy()
result["Weighted Score"] = weighted_score
top_records = result.nlargest(5, "Weighted Score")
print("\nTop 5 records by weighted score:")
print(top_records[["Age", "Weight", "EF-TTE", "Weighted Score"]])
average_score = weighted_score.mean()
above_average = int((weighted_score > average_score).sum())
print("\nAverage weighted score:", round(float(average_score), 4))
print("Records above average:", above_average)
