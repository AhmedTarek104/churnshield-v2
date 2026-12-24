# ChurnShield v2

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green)
![CatBoost](https://img.shields.io/badge/CatBoost-AUC_0.838-orange)
![Dash](https://img.shields.io/badge/Dash-2.17-red)
![MLflow](https://img.shields.io/badge/MLflow-2.11-blue)

## Business Problem

A retention team can only call a limited number of customers. ChurnShield v2 ranks customers by churn risk so those calls go to the people most likely to leave, and explains why each one was flagged.

> **About the data:** this is a portfolio project built on **10,000 synthetic bank customers** created by `src/ingest.py`. Customer lifetime value (CLV) is also a formula, not observed revenue. The results show how the system works, not what a real bank would earn.

## Solution

An end-to-end ML system that:
- Predicts each customer's churn probability
- Identifies the top 3 risk factors per customer using SHAP explainability
- Recommends specific retention actions (not just "call them")
- Estimates value at risk per customer (CLV × probability × an assumed 30% retention rate)
- Compares model targeting with random calling and with calling everyone

## Screenshots

Taken from the dashboard running on my computer. All customers are synthetic.

**Overview**

![Overview tab with risk distribution and value at risk by segment](docs/dashboard-overview.png)

**Who to call first**

![Retention priority tab with customers ranked by value at risk](docs/dashboard-priority.png)

**Model performance**

![Model performance tab](docs/dashboard-model.png)

To try it yourself, see [How to Run Locally](#how-to-run-locally).

## Key Results

| Metric | Value |
|--------|-------|
| Best Model | CatBoost |
| Test AUC | 0.838 |
| Test F1 (threshold 0.44) | 0.593 |
| Recall / precision (threshold 0.44) | 77.8% / 47.9% |
| Customers | 10,000 synthetic, 2,000 held out for testing |

### Is the model worth using?

**Yes, when calls are limited.** The test set has 432 churners among 2,000 customers.

| Calls available | Churners reached with the model | Expected with random calls | Improvement |
|---|---|---|---|
| 200 | 142 | 43 | 3.3x |
| **400** | **251 (58% of all churners)** | **86** | **2.9x** |
| 1,000 | 376 | 216 | 1.7x |

**No, when calls are cheap and unlimited.** At the assumed €10 per contact, calling everyone nets about €500K on the test set, more than the €458K from the model at its 0.20 threshold. The model starts to pay off clearly at about €100 per contact (€357K at best, against €320K).

Run `python src/targeting.py` to reproduce these tables.

### Limitations

- The data is synthetic, so real-world performance is unknown.
- The 30% retention rate, contact cost and CLV formula are assumptions.
- The 0.20 threshold was picked on the test set from a range that starts at 0.20, so its net value is not an unbiased estimate.
- The per-cost model figures also use the best threshold on the test set, so they are a best case.

## Architecture

```
data/raw/           → Customer data (10,000 synthetic customers in this version)
src/ingest.py       → Downloads the Kaggle dataset, or generates synthetic data if that fails
src/features.py     → 10+ engineered features + CLV estimation
src/preprocess.py   → Stratified 70/10/20 train/val/test split
src/train.py        → 5 models, MLflow tracking, best model selection
src/evaluate.py     → Full evaluation + business threshold optimization
src/explain.py      → SHAP global + local explainability
src/targeting.py    → Model targeting vs. random calls and calling everyone
api/main.py         → FastAPI: /predict, /predict/batch, /health, /metrics
dashboard/app.py    → 5-tab Dash dashboard (dark theme)
```

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python src/ingest.py
python src/features.py
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/explain.py
python src/targeting.py

# 3. Start the dashboard
python dashboard/app.py

# 4. Start the API
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 5. (Optional) MLflow UI
mlflow ui --host 127.0.0.1 --port 5000
```

## API Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "CreditScore": 600,
    "Geography": "Germany",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 125000,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 0,
    "EstimatedSalary": 70000
  }'
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Models | CatBoost, LightGBM, RandomForest, HistGradientBoosting, LogisticRegression |
| Explainability | SHAP (TreeExplainer) |
| Experiment Tracking | MLflow |
| API | FastAPI + Pydantic v2 |
| Dashboard | Plotly Dash + Bootstrap |
| Deployment | Render |
| Language | Python 3.13 |
