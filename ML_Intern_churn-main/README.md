# Customer Churn Predictor — ML Intern Demo Project

A small, real-world ML project ready to run with [Hugging Face ML Intern](https://github.com/huggingface/ml-intern).

---

## Project structure

```
ml_intern_churn_project/
├── config.json              # Project configuration
├── requirements.txt         # Python dependencies
├── data_loader.py           # Generate synthetic churn dataset
├── train.py                 # Training pipeline (preprocess + train + evaluate + save)
├── predict.py               # Inference on a sample customer
├── prompts.txt              # Ready-to-use ML Intern prompts
├── README.md                # This file
├── data/                    # (created after running data_loader.py)
│   └── customer_churn.csv
└── artifacts/               # (created after running train.py)
    ├── best_model.joblib
    ├── scaler.joblib
    ├── label_encoders.joblib
    ├── metrics.txt
    └── confusion_matrix.png
```

---

## Quick setup (5 minutes)

### Step 1 — Create virtual environment
```bash
# Windows (PowerShell)
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# Mac / Linux
python -m venv .venv
source .venv/bin/activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Generate dataset
```bash
python data_loader.py
```

### Step 4 — Train models
```bash
python train.py
```

### Step 5 — Test prediction
```bash
python predict.py
```

---

## Use with ML Intern

### Step 1 — Install ML Intern (if not done)
```bash
git clone https://github.com/huggingface/ml-intern.git
cd ml-intern
uv sync
uv tool install -e .
```

### Step 2 — Start ML Intern
```bash
cd /path/to/ml_intern_churn_project
ml-intern
```

### Step 3 — Paste prompts from prompts.txt
Open `prompts.txt` and copy-paste any prompt into the ML Intern CLI.

---

## Sample output (after train.py)

```
============================================================
CUSTOMER CHURN PREDICTION PIPELINE
============================================================
Loaded dataset: data/customer_churn.csv  |  Shape: (1000, 10)

--- Preprocessing ---
  Filled missing in 'total_charges' with median
  Encoded 'gender': ['Female', 'Male']
  Encoded 'contract_type': ['Month-to-month', 'One year', 'Two year']
  ...
  Train size: 800  |  Test size: 200

--- Training LogisticRegression ---
  Accuracy : 0.xxxx
  F1-score : 0.xxxx
  ROC-AUC  : 0.xxxx

--- Training RandomForest ---
  Accuracy : 0.xxxx
  F1-score : 0.xxxx
  ROC-AUC  : 0.xxxx

*** Best model: RandomForest ***

--- Saving Artifacts ---
Saved model      : artifacts/best_model.joblib
Saved scaler     : artifacts/scaler.joblib
Saved report     : artifacts/metrics.txt
Saved plot       : artifacts/confusion_matrix.png

DONE. Check artifacts/ folder for outputs.
```

---

## Next steps (after baseline)
- Add more models (XGBoost, LightGBM)
- Hyperparameter tuning
- Feature engineering
- Cross-validation
- Deploy as API

---

## License
MIT — use freely for learning and projects.
