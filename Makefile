.PHONY: install generate train pipeline api dashboard test mlflow monitor

install:
	python -m pip install -r requirements.txt

generate:
	python scripts/generate_data.py --n-customers 8000 --seed 42

train:
	python scripts/train_model.py --seed 42

pipeline:
	python scripts/run_pipeline.py

api:
	uvicorn app.api.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/streamlit_app.py

mlflow:
	mlflow ui --backend-store-uri file:artifacts/mlruns --port 5001

test:
	pytest -q

monitor:
	python scripts/monthly_monitoring.py
