"""
train.py
--------
Main training pipeline for Customer Churn Prediction.
Loads data, preprocesses, trains models (with hyperparameter tuning),
evaluates, generates feature importance plots, and saves artifacts.

Models:
  - LogisticRegression (baseline)
  - RandomForest (with GridSearchCV hyperparameter tuning)
  - XGBoost (gradient boosting)

Usage:
    python train.py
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

from sklearn.model_selection import train_test_split, GridSearchCV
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
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def load_config(path="config.json"):
    """Load project configuration."""
    with open(path, "r") as f:
        return json.load(f)


def load_data(path):
    """Load dataset from CSV."""
    df = pd.read_csv(path)
    print(f"Loaded dataset: {path}  |  Shape: {df.shape}")
    return df


def plot_churn_distribution(df, target_col, artifacts_dir="artifacts"):
    """
    Plot and save a bar chart showing the churn class distribution
    with counts and percentages annotated on each bar.
    """
    os.makedirs(artifacts_dir, exist_ok=True)

    counts = df[target_col].value_counts().sort_index()
    labels = ["No Churn (0)", "Churn (1)"]
    total = len(df)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values, color=["#3498db", "#e74c3c"],
                  edgecolor="white", width=0.5)

    # Annotate each bar with count and percentage
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom",
                fontsize=13, fontweight="bold")

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Churn Distribution", fontsize=14, fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="y", alpha=0.3)
    sns.despine()
    plt.tight_layout()

    plot_path = os.path.join(artifacts_dir, "churn_distribution.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot       : {plot_path}")


def preprocess(df, target_col):
    """
    Preprocess the dataframe:
    - Fill missing values
    - Encode categorical columns
    - Scale numeric columns
    Returns X_train, X_test, y_train, y_test, scaler, label_encoders, feature_names
    """
    df = df.copy()

    # --- Handle missing values ---
    # Numeric: fill with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Filled missing in '{col}' with median ({median_val})")

    # Categorical: fill with mode
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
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

    # --- Verify no NaN remain after cleaning ---
    remaining_nan = df.isnull().sum().sum()
    print(f"  Remaining NaN after cleaning: {remaining_nan}")

    # --- Split features and target ---
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = list(X.columns)

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Reset index to avoid alignment issues during scaling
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

    # --- Safety: fill any residual NaN with 0 ---
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)

    # Final NaN check
    print(f"  Final NaN in X_train: {X_train.isnull().sum().sum()}")
    print(f"  Final NaN in X_test : {X_test.isnull().sum().sum()}")

    return X_train, X_test, y_train, y_test, scaler, label_encoders, feature_names


def tune_random_forest(X_train, y_train):
    """
    Hyperparameter tuning for RandomForest using GridSearchCV.
    Returns the best estimator and best parameters.
    """
    print("\n--- Hyperparameter Tuning: RandomForest (GridSearchCV) ---")

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }

    rf_base = RandomForestClassifier(random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
    )

    grid_search.fit(X_train, y_train)

    print(f"  Best F1 (CV): {grid_search.best_score_:.4f}")
    print(f"  Best params : {grid_search.best_params_}")

    return grid_search.best_estimator_, grid_search.best_params_


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Train LogisticRegression, tuned RandomForest, and XGBoost.
    Evaluate each model and return results dict + best model name.
    """
    # --- Tune RandomForest first ---
    tuned_rf, rf_best_params = tune_random_forest(X_train, y_train)

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "RandomForest (Tuned)": tuned_rf,
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        ),
    }

    results = {}
    best_model = None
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
            best_model = name

    # Store RF tuning params in results for reporting
    results["RandomForest (Tuned)"]["best_params"] = rf_best_params

    print(f"\n*** Best model: {best_model} (F1={best_f1:.4f}) ***")
    return results, best_model


def plot_feature_importance(results, feature_names, artifacts_dir="artifacts"):
    """
    Generate and save feature importance plots for tree-based models
    (RandomForest and XGBoost). Saves a combined figure to artifacts/.
    """
    tree_models = {}
    for name, res in results.items():
        model = res["model"]
        if hasattr(model, "feature_importances_"):
            tree_models[name] = model

    if not tree_models:
        print("  No tree-based models found -- skipping feature importance plot.")
        return

    n_models = len(tree_models)
    fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, 8))
    if n_models == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, tree_models.items()):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        sorted_names = [feature_names[i] for i in indices]
        sorted_importances = importances[indices]

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_names)))
        ax.barh(
            range(len(sorted_names)),
            sorted_importances[::-1],
            color=colors[::-1],
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_yticks(range(len(sorted_names)))
        ax.set_yticklabels(sorted_names[::-1], fontsize=11)
        ax.set_xlabel("Importance", fontsize=12)
        ax.set_title(f"Feature Importance - {name}", fontsize=13, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(artifacts_dir, "feature_importance.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot       : {plot_path}")


def save_artifacts(results, best_model_name, scaler, label_encoders,
                   feature_names, artifacts_dir="artifacts"):
    """Save best model, scaler, encoders, metrics report, confusion matrices,
    and feature importance plots."""
    os.makedirs(artifacts_dir, exist_ok=True)

    # --- Save best model ---
    best_model = results[best_model_name]["model"]
    model_path = os.path.join(artifacts_dir, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"Saved model      : {model_path}")

    # --- Save scaler ---
    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler     : {scaler_path}")

    # --- Save label encoders ---
    encoders_path = os.path.join(artifacts_dir, "label_encoders.joblib")
    joblib.dump(label_encoders, encoders_path)
    print(f"Saved encoders   : {encoders_path}")

    # --- Save metrics report ---
    report_path = os.path.join(artifacts_dir, "metrics.txt")
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("CUSTOMER CHURN PREDICTION - METRICS REPORT\n")
        f.write("=" * 60 + "\n\n")
        for name, res in results.items():
            tag = " <<<< BEST" if name == best_model_name else ""
            f.write(f"Model: {name}{tag}\n")
            f.write(f"  Accuracy : {res['accuracy']}\n")
            f.write(f"  F1-score : {res['f1_score']}\n")
            f.write(f"  ROC-AUC  : {res['roc_auc']}\n")

            # Include RF tuning results if available
            if "best_params" in res:
                f.write("\n  GridSearchCV Best Parameters:\n")
                for param, val in res["best_params"].items():
                    f.write(f"    {param}: {val}\n")

            f.write(f"\n  Classification Report:\n{res['classification_report']}\n")
            f.write("-" * 60 + "\n\n")
        f.write(f"Best model: {best_model_name}\n")
        f.write(f"Random state: {RANDOM_STATE}\n")
    print(f"Saved report     : {report_path}")

    # --- Save confusion matrix plot (best model) ---
    cm = results[best_model_name]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot       : {cm_path}")

    # --- Save feature importance plot ---
    plot_feature_importance(results, feature_names, artifacts_dir)


def main():
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION PIPELINE")
    print(f"Random state: {RANDOM_STATE}")
    print("=" * 60)

    # Load config
    config = load_config()

    # Load data
    df = load_data(config["dataset_path"])

    # Plot churn distribution (raw data, before preprocessing)
    print("\n--- Churn Distribution ---")
    plot_churn_distribution(df, config["target_column"], config["artifacts_dir"])

    # Preprocess
    print("\n--- Preprocessing ---")
    X_train, X_test, y_train, y_test, scaler, label_encoders, feature_names = preprocess(
        df, config["target_column"]
    )

    # Train & evaluate (includes RF hyperparameter tuning + XGBoost)
    results, best_model_name = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Save artifacts
    print("\n--- Saving Artifacts ---")
    save_artifacts(
        results, best_model_name, scaler, label_encoders,
        feature_names, config["artifacts_dir"]
    )

    print("\n" + "=" * 60)
    print("DONE. Check artifacts/ folder for outputs.")
    print("=" * 60)


if __name__ == "__main__":
    main()
