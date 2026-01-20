import pandas as pd
import numpy as np

def perform_feature_engineering(df):
    df = df.copy()

    if "transaction_id" not in df.columns:
        df.insert(0, "transaction_id", [f"TX{1000+i}" for i in range(len(df))])

    numeric = []
    for col in df.columns:
        if col == "transaction_id":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)

    if len(numeric) == 0:
        df["amount"] = np.random.randint(100, 10000, size=len(df))
        df["device_change"] = np.random.rand(len(df))
        numeric = ["amount", "device_change"]

    df[numeric] = df[numeric].fillna(0)

    variances = df[numeric].var().sort_values(ascending=False)
    top_features = variances.index.tolist()[:3]

    while len(top_features) < 3:
        top_features.append(top_features[0])

    return df, top_features
