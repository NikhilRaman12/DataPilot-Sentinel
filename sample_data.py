"""
Generates a realistic sample sales dataset for testing the DA Agent.
Run once: python sample_data.py
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

regions    = ["North", "South", "East", "West"]
categories = ["Electronics", "Clothing", "Food", "Sports", "Books"]

df = pd.DataFrame({
    "order_id":    range(1001, 1001 + n),
    "region":      np.random.choice(regions, n),
    "category":    np.random.choice(categories, n),
    "quantity":    np.random.randint(1, 20, n),
    "unit_price":  np.round(np.random.uniform(5, 500, n), 2),
    "discount":    np.round(np.random.uniform(0, 0.4, n), 2),
    "rating":      np.round(np.random.uniform(1, 5, n), 1),
})

df["revenue"] = np.round(
    df["quantity"] * df["unit_price"] * (1 - df["discount"]), 2
)

# Inject ~5% missing values to make EDA interesting
for col in ["unit_price", "rating", "discount"]:
    mask = np.random.choice([True, False], n, p=[0.05, 0.95])
    df.loc[mask, col] = np.nan

df.to_csv("sample_sales.csv", index=False)
print(f"sample_sales.csv created — {n} rows, {df.shape[1]} columns")
print(df.head())
