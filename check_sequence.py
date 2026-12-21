import pandas as pd

df = pd.read_csv("transactions_test.csv")

print("Rows:", len(df))

print("\nTop customers:\n")

print(df["customer_id"].value_counts().head(20))