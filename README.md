# Customer Segmentation, Churn Prediction, and Retention Decision Engine

Production-style ML + analytics application for growth/CRM/lifecycle teams. The system generates realistic synthetic business data, builds customer behavior features, segments customers, predicts churn risk, estimates value at risk, and recommends retention actions via API and dashboard.

## Business Problem
Internal teams need to answer:
- Which segments drive value?
- Who is likely to churn soon?
- Which at-risk users should be prioritized?
- Which retention action should be triggered?
- What revenue can potentially be saved?

## Why Synthetic Data
Real retention datasets are often private and hard to share. This project uses configurable synthetic generation to reproduce realistic behaviors (value tiers, support friction, payment failures, discount dependency, noisy labels, and data quality issues) while remaining runnable end-to-end with no external data source.

## Synthetic Data Assumptions
- Multiple latent customer profiles (loyal, discount-sensitive, low-engagement, support-heavy, payment-friction)
- Churn probability is a function of engagement, support load, payment failures, recency/frequency, and noise
- Imperfections are injected: missing values, duplicates, outliers, inconsistent categories, noisy labels
- Deterministic generation through fixed seed

## Architecture
- `ml/synthetic`: synthetic raw tables generation
- `ml/data`: schema validation, parsing, cleaning
- `ml/features`: customer-level feature engineering
- `ml/segmentation`: RFM + KMeans segmenting
- `ml/training`: baseline logistic vs calibrated XGBoost
- `ml/explainability`: SHAP global/local drivers
- `ml/inference`: scoring + retention decision logic
- `ml/monitoring`: drift and inference logging scaffolding
- `app/api`: FastAPI endpoints
- `dashboard`: Streamlit business dashboard
- `artifacts/mlruns`: MLflow tracking

## Project Structure
```
project/
├── app/
│   ├── api/
│   │   ├── main.py
│   │   └── routers/
│   ├── core/
│   ├── schemas/
│   └── services/
├── ml/
│   ├── data/
│   ├── synthetic/
│   ├── features/
│   ├── segmentation/
│   ├── training/
│   ├── inference/
│   ├── explainability/
│   └── monitoring/
├── dashboard/
├── data/
├── scripts/
├── configs/
├── tests/
├── artifacts/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── Makefile
└── README.md
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## One-command pipeline
```bash
make pipeline
```

## Data Generation
```bash
python scripts/generate_data.py --n-customers 8000 --seed 42
```
Outputs CSVs under `data/raw/`.

## Training
```bash
python scripts/train_model.py --seed 42
```
Outputs:
- Processed tables + features in `data/processed/`
- Model artifacts + metrics in `artifacts/`
- MLflow run logs in `artifacts/mlruns/`

## API
Start API:
```bash
uvicorn app.api.main:app --reload --port 8000
```

Endpoints:
- `GET /health`
- `POST /data/generate`
- `POST /train`
- `POST /predict/customer`
- `POST /predict/batch`
- `GET /segments/summary`
- `GET /customer/{customer_id}`
- `GET /retention/recommendations/{customer_id}`
- `GET /metrics/model`
- `GET /metrics/business`

## Dashboard
```bash
streamlit run dashboard/streamlit_app.py
```
Dashboard sections:
- Executive overview KPI cards
- Segment distribution
- Churn risk leaderboard
- Customer detail and recommendation
- Model metrics + feature importance
- What-if campaign targeting simulator

## MLflow
```bash
mlflow ui --backend-store-uri file:artifacts/mlruns --port 5001
```
Tracks parameters, metrics, and model artifacts.

## Docker
```bash
docker-compose up --build
```
Services:
- API at `:8000`
- Dashboard at `:8501`
- MLflow UI at `:5001`

## Example Requests
Generate data:
```bash
curl -X POST http://localhost:8000/data/generate -H "Content-Type: application/json" -d '{"n_customers": 8000, "random_seed": 42}'
```
Train:
```bash
curl -X POST http://localhost:8000/train -H "Content-Type: application/json" -d '{"random_seed": 42}'
```
Predict customer:
```bash
curl -X POST http://localhost:8000/predict/customer -H "Content-Type: application/json" -d '{"customer_id": "C100001"}'
```

## Model Metrics (logged)
- ROC-AUC
- PR-AUC
- Precision/Recall/F1
- Confusion matrix counts
- Lift at top decile
- Recommended operating threshold

## Business Metrics (logged)
- Base churn rate
- Customers scored
- Expected recoverable value for top-risk cohort

## Retention Engine Logic
Rule-based policy combines churn probability + value + friction signals:
- `no_intervention`
- `onboarding_education_email`
- `targeted_discount_credit`
- `proactive_support_outreach`
- `payment_recovery_reminder`
- `loyalty_upgrade_incentive`

Each recommendation includes reason, priority, expected impact, and rule trace.

## Monitoring Scaffolding
- Feature drift (PSI)
- Prediction drift
- Segment distribution drift
- Class balance shift
- Inference log store
- Monthly monitoring script (`scripts/monthly_monitoring.py`)

## Tests
```bash
pytest -q
```
Includes synthetic generation, feature/segmentation validation, health endpoint, and inference flow.

## Limitations
- Synthetic relationships are realistic but still simulated
- Retention impact is heuristic proxy, not causal uplift
- SHAP can be expensive on very large datasets

## Future Improvements
- Add uplift modeling and treatment optimization
- Add online feature store integration
- Add production-grade auth, RBAC, and audit trails
- Add CI/CD and model registry promotion workflow
- Add alerting thresholds for drift and SLA breaches
