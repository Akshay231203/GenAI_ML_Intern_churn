"""
train_baseline.py
-----------------
Baseline training pipeline for Customer Churn Prediction.
This is the version BEFORE ML Intern modifications (no XGBoost, no RF tuning, no feature importance plot).

Models in this baseline:
- LogisticRegression
- RandomForest

Usage:
    python train_baseline.py

Outputs saved to artifacts/:
- best_model.joblib
- scaler.joblib
- label_encoders.joblib
- metrics.txt
- confusion_matrix.png
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


def load_config(path="config.json"):
    """Load project configuration."""
    with open(path, "r") as f:
        return json.load(f)


def load_data(path):
    """Load dataset from CSV."""
    df = pd.read_csv(path)
    print(f"Loaded dataset: {path}  |  Shape: {df.shape}")
    return df


def preprocess(df, target_col):
    """
    Preprocess the dataframe:
    - Fill missing values
    - Encode categorical columns
    - Scale numeric columns

    Returns:
        X_train, X_test, y_train, y_test, scaler, label_encoders
    """
    df = df.copy()

    # --- Identify numeric and categorical columns ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # --- Handle missing values ---
    # Numeric: fill with median (use assignment, not inplace)
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Filled missing in '{col}' with median ({median_val})")

    # Categorical: fill with mode (use assignment, not inplace)
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  Filled missing in '{col}' with mode ({mode_val})")

    # --- Encode categorical columns ---
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"  Encoded '{col}': {list(le.classes_)}")

    # --- Split features and target ---
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Reset index to avoid alignment issues later
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    print(f"  Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

    # --- Scale numeric features ---
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    print("  Scaling applied to numeric columns.")

    # Safety: ensure no NaN remains
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)

    return X_train, X_test, y_train, y_test, scaler, label_encoders


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Train LogisticRegression and RandomForest.
    Evaluate each model and return results dict + best model name.
    """
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
        ),
    }

    results = {}
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_proba)

        results[name] = {
            "accuracy": round(acc, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc, 4),
            "classification_report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "model": model,
        }

        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1-score : {f1:.4f}")
        print(f"  ROC-AUC  : {roc:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    print(f"\n*** Best model: {best_model_name} (F1={best_f1:.4f}) ***")
    return results, best_model_name


def save_artifacts(results, best_model_name, scaler, label_encoders, artifacts_dir="artifacts"):
    """Save best model, scaler, encoders, metrics report, and confusion matrix plot."""
    os.makedirs(artifacts_dir, exist_ok=True)

    # Save best model
    best_model = results[best_model_name]["model"]
    model_path = os.path.join(artifacts_dir, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"Saved model      : {model_path}")

    # Save scaler
    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler     : {scaler_path}")

    # Save label encoders
    encoders_path = os.path.join(artifacts_dir, "label_encoders.joblib")
    joblib.dump(label_encoders, encoders_path)
    print(f"Saved encoders   : {encoders_path}")

    # Save metrics report
    report_path = os.path.join(artifacts_dir, "metrics.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("CUSTOMER CHURN PREDICTION - METRICS REPORT (BASELINE)\n")
        f.write("=" * 60 + "\n\n")

        for name, res in results.items():
            tag = " <<<< BEST" if name == best_model_name else ""
            f.write(f"Model: {name}{tag}\n")
            f.write(f"  Accuracy : {res['accuracy']}\n")
            f.write(f"  F1-score : {res['f1_score']}\n")
            f.write(f"  ROC-AUC  : {res['roc_auc']}\n\n")
            f.write(f"  Classification Report:\n{res['classification_report']}\n")
            f.write("-" * 60 + "\n\n")

        f.write(f"Best model: {best_model_name}\n")

    print(f"Saved report     : {report_path}")

    # Save confusion matrix plot for best model
    cm = results[best_model_name]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()

    cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    print(f"Saved plot       : {cm_path}")


def main():
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION PIPELINE (BASELINE)")
    print("=" * 60)

    config = load_config()
    df = load_data(config["dataset_path"])

    print("\n--- Preprocessing ---")
    X_train, X_test, y_train, y_test, scaler, label_encoders = preprocess(
        df, config["target_column"]
    )

    results, best_model_name = train_and_evaluate(X_train, X_test, y_train, y_test)

    print("\n--- Saving Artifacts ---")
    save_artifacts(results, best_model_name, scaler, label_encoders, config.get("artifacts_dir", "artifacts"))

    print("\n" + "=" * 60)
    print("DONE. Check artifacts/ folder for outputs.")
    print("=" * 60)


def _ensure_baseline_notice():
    # Small helper so the filename is self-explanatory when someone opens it.
    pass


if __name__ == "__main__":
    main()
