import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
import base64
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split


# ----------------------------------------------------------
#  MODEL 1 — RANDOM FOREST FRAUD DETECTION
# ----------------------------------------------------------
def model_random_forest(df, features):
    df = df.copy()
    for f in features:
        if f not in df.columns:
            df[f] = 0

    X = df[features]

    # synthetic labels for demo use
    rng = np.random.default_rng(42)
    y_fake = rng.integers(0, 2, size=len(df))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_fake, test_size=0.3, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        random_state=42
    )
    model.fit(X_train, y_train)

    fraud_score = model.predict_proba(X)[:, 1]

    scaler = MinMaxScaler()
    fraud_score = scaler.fit_transform(fraud_score.reshape(-1, 1)).flatten()
    df["fraud_score"] = fraud_score

    return df


# ----------------------------------------------------------
#  MODEL 2 — UNSUPERVISED K-MEANS CLUSTERING
# ----------------------------------------------------------
def model_kmeans(df, features):
    df = df.copy()
    for f in features:
        if f not in df.columns:
            df[f] = 0

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(df[features])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    df["fraud_score"] = clusters / 2.0  # convert to 0–1 range
    return df


# ----------------------------------------------------------
#  MODEL 3 — RED FLAG PRIORITIZATION (Z-SCORE)
# ----------------------------------------------------------
def model_redflag(df, features):
    df = df.copy()
    for f in features:
        if f not in df.columns:
            df[f] = 0

    X = df[features]
    z = ((X - X.mean()) / X.std(ddof=0)).abs().mean(axis=1)

    fraud_score = (z - z.min()) / (z.max() - z.min())
    df["fraud_score"] = fraud_score.clip(0, 1)

    return df


# ----------------------------------------------------------
# MAIN ANALYSIS CONTROLLER
# ----------------------------------------------------------
def analyze_fraud(df, feat_imp, model_name):
    df = df.copy()

    # Choose model
    if model_name == "random_forest":
        df = model_random_forest(df, feat_imp)
    elif model_name == "kmeans":
        df = model_kmeans(df, feat_imp)
    elif model_name == "redflag":
        df = model_redflag(df, feat_imp)
    else:
        raise ValueError("Invalid model selected")

    # Fraud threshold
    df["fraud_label"] = (df["fraud_score"] > 0.55).astype(int)

    # Priority mapping
    def priority(x):
        if x > 0.75:
            return "HIGH"
        elif x > 0.55:
            return "MEDIUM"
        else:
            return "LOW"

    df["fraud_priority"] = df["fraud_score"].apply(priority)

    fraud_count = int(df["fraud_label"].sum())
    nonfraud_count = int(len(df) - fraud_count)
    summary = f"Total: {len(df)} | Frauds: {fraud_count} | Non-Frauds: {nonfraud_count}"

    return df, summary, fraud_count, nonfraud_count


# ----------------------------------------------------------
# CHART FUNCTIONS (UNTOUCHED)
# ----------------------------------------------------------
def fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close()
    return encoded


def generate_gauge(df):
    score = float(df["fraud_score"].mean()) if "fraud_score" in df.columns else 0.0

    fig, ax = plt.subplots(figsize=(5, 2.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.barh(0.5, 0.33, height=0.3, color="#2ecc71")
    ax.barh(0.5, 0.33, left=0.33, height=0.3, color="#f1c40f")
    ax.barh(0.5, 0.34, left=0.66, height=0.3, color="#e74c3c")

    ax.plot([score, score], [0.35, 0.8], color="#111", linewidth=3)
    ax.text(0.5, 0.05, f"Risk: {score:.2f}", ha="center", fontsize=12, fontweight="bold")
    ax.set_title("Fraud Meter", fontsize=14, fontweight="bold")
    return fig_to_base64()


def generate_pie(f, nf):
    fig, ax = plt.subplots(figsize=(4, 4))
    sizes = [f, nf]
    labels = ["Fraud", "Non-Fraud"]
    colors = ["#e74c3c", "#2ecc71"]
    if sum(sizes) == 0:
        sizes = [0, 1]
    ax.pie(sizes, labels=labels, autopct="%1.1f%%", colors=colors)
    ax.set_title("Fraud Ratio", fontsize=14, fontweight="bold")
    return fig_to_base64()


def generate_bar(df):
    fig, ax = plt.subplots(figsize=(4, 3))
    counts = df["fraud_priority"].value_counts().reindex(["LOW","MEDIUM","HIGH"]).fillna(0)
    colors = ["#2ecc71","#f39c12","#e74c3c"]
    counts.plot(kind="bar", color=colors, ax=ax)
    ax.set_ylabel("Count")
    ax.set_title("Fraud Levels", fontsize=12, fontweight="bold")
    return fig_to_base64()
