import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

# ==============================
# 1. Load Dataset
# ==============================

df = pd.read_csv("transactions_test.csv")

print("Original Rows:", len(df))

# ==============================
# 2. Convert Transaction Time
# ==============================

df["transaction_time"] = pd.to_datetime(
    df["transaction_time"],
    errors="coerce"
)

df["time_value"] = (
    df["transaction_time"].dt.hour +
    df["transaction_time"].dt.minute / 60
)

# ==============================
# 3. Encode Payment Channel
# ==============================

channel_map = {
    "card": 0,
    "upi": 1,
    "wallet": 2,
    "bank_transfer": 3
}

df["payment_channel"] = (
    df["payment_channel"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(channel_map)
)

# ==============================
# 4. Select Features
# ==============================

features = [
    "transaction_amount",
    "time_value",
    "geo_distance_from_last_txn",
    "payment_channel"
]

# ==============================
# 5. Convert Features to Numeric
# ==============================

for col in features:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# ==============================
# 6. Remove Invalid Rows
# ==============================

df = df.dropna(
    subset=features +
    ["customer_id", "transaction_time", "is_fraud"]
).copy()

print("Rows After Cleaning:", len(df))

# ==============================
# 7. Sort Transactions
# ==============================

df = df.sort_values(
    ["customer_id", "transaction_time"]
)

# ==============================
# 8. Scale Features
# ==============================

scaler = StandardScaler()

df[features] = scaler.fit_transform(
    df[features]
)

joblib.dump(
    scaler,
    "sequence_scaler.pkl"
)

# ==============================
# 9. Create Sequences
# ==============================

X = []
Y = []

for customer in df["customer_id"].unique():

    temp = df[
        df["customer_id"] == customer
    ]

    if len(temp) >= 6:

        values = temp[features].values
        labels = temp["is_fraud"].values

        for i in range(len(temp) - 5):

            # 5 previous transactions
            X.append(
                values[i:i+5]
            )

            # Predict the next transaction
            Y.append(
                labels[i+5]
            )

X = np.array(
    X,
    dtype=np.float32
)

Y = np.array(
    Y,
    dtype=np.int32
)

# ==============================
# 10. Display Results
# ==============================

print()
print("X Shape:", X.shape)
print("Y Shape:", Y.shape)

print()
print(
    "Legitimate Sequences:",
    np.sum(Y == 0)
)

print(
    "Fraud Sequences:",
    np.sum(Y == 1)
)

print(
    "Fraud Percentage:",
    round(
        np.sum(Y == 1) /
        len(Y) * 100,
        2
    ),
    "%"
)

# ==============================
# 11. Check NaN
# ==============================

print()
print("NaN Values:", np.isnan(X).sum())
print("Infinite Values:", np.isinf(X).sum())

# ==============================
# 12. Save
# ==============================

np.save("X.npy", X)
np.save("Y.npy", Y)

print()
print("Sequences Saved Successfully")