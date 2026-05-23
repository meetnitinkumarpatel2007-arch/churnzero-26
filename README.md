# ChurnZero 26 — Smart Retention Engine

An end-to-end bank customer churn prediction and retention system built for the **ChurnZero Hackathon**.

## Overview

ChurnZero 26 predicts which banking customers are likely to churn and recommends personalised retention actions using a machine-learning ensemble model. The Streamlit dashboard gives three views:

| Page | Purpose |
|------|---------|
| Executive View | Portfolio-wide churn risk KPIs, distribution charts, top-10 at-risk customers |
| Scenario Analysis | Enter any customer profile and get real-time CLV + retention action |
| Campaign Manager | Look up a customer by ID and get an actionability score + protocol |

## Project Structure

```
churnzero_26/
├── app/
│   └── app.py            # Streamlit dashboard (main entry point)
├── data/
│   └── raw/
│       └── churn.csv     # Model predictions output (customer_id | churn_prediction | churn_probability)
├── models/
│   ├── ensemble.pkl      # Trained XGBoost + LightGBM VotingClassifier
│   └── feature_cols.pkl  # Feature column list for inference
├── src/
│   ├── preprocess.py     # Feature engineering + SMOTE balancing
│   ├── train.py          # Model training script
│   ├── actionability.py  # CLV, actionability score, segment + budget logic
│   ├── analytics.py      # Portfolio-level metric helpers
│   └── clv.py            # CLV convenience re-exports
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-train the model
```bash
# Run from the project root with the full dataset in data/raw/
python -m src.train
```

### 3. Launch the dashboard
```bash
# Run from the project root (churnzero_26/)
streamlit run app/app.py
```

## Model Architecture

- **Algorithm:** Soft-voting ensemble of XGBoost + LightGBM
- **Class imbalance:** Handled with SMOTE on the training split
- **Feature engineering:** Balance trend, digital drop flag, credit utilisation, tenure velocity, engagement score
- **Output columns in churn.csv:**
  - `customer_id` — unique customer identifier
  - `churn_prediction` — binary label (1 = churn)
  - `churn_probability` — calibrated probability of churn

## Business Logic

- **Actionability Score** = P(Churn) × CLV × P(Campaign Success)
- **Segmentation** uses a 2×2 matrix of (High/Low CLV) × (High/Low Risk)
- **Retention Budget** is tiered by CLV:
  - CLV > ₹25L → RM Visit (₹5,000)
  - CLV > ₹1.5L → Fee Waiver / Loan Offer (₹1,500)
  - CLV > ₹50k → Cashback / Reward Points (₹200)
  - Below threshold → Let churn (cost > value)

## Requirements

See `requirements.txt`. Key dependencies:
- `streamlit` — dashboard UI
- `xgboost`, `lightgbm` — ensemble model
- `scikit-learn` — pipeline and metrics
- `imbalanced-learn` — SMOTE
- `matplotlib` — in-dashboard charts
- `joblib` — model serialisation
