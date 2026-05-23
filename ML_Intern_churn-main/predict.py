"""
predict.py
----------
Simple inference script.
Loads the saved model and predicts churn for a sample customer.

Usage:
    python predict.py
"""

import numpy as np
import pandas as pd
import joblib


def predict_churn(sample_dict):
    """
    Predict churn for a single customer.
    sample_dict: dictionary with raw feature values.
    """
    # Load artifacts
    model = joblib.load("artifacts/best_model.joblib")
    scaler = joblib.load("artifacts/scaler.joblib")
    label_encoders = joblib.load("artifacts/label_encoders.joblib")

    # Convert to DataFrame
    df = pd.DataFrame([sample_dict])

    # --- Encode categorical columns (same encoders used during training) ---
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col])

    # --- Get the exact numeric columns the scaler was trained on ---
    # scaler.feature_names_in_ stores column names from fit()
    scaler_cols = list(scaler.feature_names_in_)

    # --- Get the exact feature order the model expects ---
    # model.feature_names_in_ stores column names from fit()
    model_cols = list(model.feature_names_in_)

    # --- Reorder dataframe columns to match model's expected order ---
    df = df[model_cols]

    # --- Scale only the columns the scaler was trained on ---
    df[scaler_cols] = scaler.transform(df[scaler_cols])

    # --- Predict ---
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return prediction, probability


def main():
    # --- Sample customer ---
    sample_customer = {
        "gender": "Male",
        "senior_citizen": 0,
        "tenure": 5,
        "contract_type": "Month-to-month",
        "tech_support": "No",
        "online_security": "No",
        "payment_method": "Electronic check",
        "monthly_charges": 85.50,
        "total_charges": 420.00,
    }

    print("=" * 50)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 50)
    print("\nInput:")
    for k, v in sample_customer.items():
        print(f"  {k}: {v}")

    prediction, probability = predict_churn(sample_customer)

    print(f"\nPrediction : {'CHURN' if prediction == 1 else 'NO CHURN'}")
    print(f"Probability: {probability:.2%}")
    print("=" * 50)


if __name__ == "__main__":
    main()
