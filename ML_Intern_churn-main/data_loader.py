"""
data_loader.py
--------------
Generates a realistic synthetic Customer Churn dataset.
Run this once to create data/customer_churn.csv before training.

Usage:
    python data_loader.py
"""

import os
import numpy as np
import pandas as pd

def generate_churn_data(n_samples=1000, seed=42):
    """Generate a realistic synthetic churn dataset."""
    np.random.seed(seed)

    # --- Numeric features ---
    tenure = np.random.randint(1, 72, size=n_samples)                  # months
    monthly_charges = np.round(np.random.uniform(18.0, 120.0, n_samples), 2)
    total_charges = np.round(tenure * monthly_charges * np.random.uniform(0.85, 1.05, n_samples), 2)

    # --- Categorical features ---
    gender = np.random.choice(["Male", "Female"], size=n_samples)
    senior_citizen = np.random.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    contract_type = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.50, 0.25, 0.25]
    )
    tech_support = np.random.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])
    online_security = np.random.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.25, 0.20, 0.20]
    )

    # --- Target: churn (realistic logic) ---
    # Higher churn probability for: month-to-month, no tech support, high charges, low tenure
    churn_prob = (
        0.15
        + 0.25 * (contract_type == "Month-to-month")
        + 0.10 * (tech_support == "No")
        + 0.10 * (online_security == "No")
        + 0.05 * (senior_citizen == 1)
        + 0.002 * monthly_charges
        - 0.004 * tenure
    )
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    churn = np.random.binomial(1, churn_prob)

    # --- Inject a small number of missing values (realistic) ---
    total_charges_with_nan = total_charges.astype(float)
    missing_idx = np.random.choice(n_samples, size=15, replace=False)
    total_charges_with_nan[missing_idx] = np.nan

    # --- Build DataFrame ---
    df = pd.DataFrame({
        "gender": gender,
        "senior_citizen": senior_citizen,
        "tenure": tenure,
        "contract_type": contract_type,
        "tech_support": tech_support,
        "online_security": online_security,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges_with_nan,
        "churn": churn
    })

    return df


def main():
    # Create data directory
    os.makedirs("data", exist_ok=True)

    # Generate dataset
    df = generate_churn_data(n_samples=1000, seed=42)

    # Save to CSV
    output_path = "data/customer_churn.csv"
    df.to_csv(output_path, index=False)

    # Print summary
    print(f"Dataset generated: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Churn distribution:\n{df['churn'].value_counts()}")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")


if __name__ == "__main__":
    main()
