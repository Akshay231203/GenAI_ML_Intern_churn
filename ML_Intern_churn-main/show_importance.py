"""Extract and print feature importances from the saved best model."""
import joblib
import numpy as np

features = [
    "gender", "senior_citizen", "tenure", "contract_type",
    "tech_support", "online_security", "payment_method",
    "monthly_charges", "total_charges",
]

model = joblib.load("artifacts/best_model.joblib")
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

print("Feature Importance - RandomForest (Tuned)")
print("=" * 45)
for rank, i in enumerate(indices, 1):
    bar = "#" * int(importances[i] * 50)
    print(f"  {rank}. {features[i]:<20s} {importances[i]:.4f}  {bar}")
