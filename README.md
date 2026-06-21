# Health Screening Dashboard

Production-ready ML healthcare screening prototype for resume and interview demos.

Built with **Streamlit**, **FastAPI**, **SQLAlchemy**, **MLflow**, **SHAP**, **scikit-learn**, and **XGBoost**.

> **Disclaimer:** Educational prototype only. Not a medical device.

## Production Architecture

```text
Streamlit UI (app/)
    ↓ HTTP
FastAPI (api/)
    ↓
Service layer (services/)
    ↓
Preprocessing + model loaders (ml/)
    ↓
Artifacts (artifacts/) + MLflow (mlruns/)
    ↓
Database (SQLite / PostgreSQL) + JSON logs (logs/)
```

## Features

| Feature | Technology |
|---------|------------|
| REST API | FastAPI + Swagger docs |
| Database | SQLAlchemy (SQLite default, PostgreSQL via env) |
| Model versioning | MLflow + DB registry |
| Explainability | SHAP (tree models) + permutation importance (SVM) |
| Monitoring | Structured JSON logs + prediction audit trail |
| ML models | XGBoost, SVM, Random Forest |

## Setup

```powershell
cd D:\KPR
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/init_db.py
python -m training.train_all
```

## Run (two terminals)

**Terminal 1 — API:**
```powershell
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 — UI:**
```powershell
streamlit run app/Home.py
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- MLflow UI: `mlflow ui --backend-store-uri mlruns`

## PostgreSQL (optional)

```powershell
$env:DATABASE_URL="postgresql://user:pass@localhost:5432/health_screening"
python scripts/init_db.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/users/register` | Register patient |
| POST | `/api/v1/predict/heart` | Heart screening |
| POST | `/api/v1/predict/kidney` | Kidney screening |
| POST | `/api/v1/predict/diabetes` | Diabetes screening |
| POST | `/api/v1/predict/general` | Symptom-based prediction |
| GET | `/api/v1/models` | Active model versions |
| GET | `/api/v1/logs/predictions` | Prediction audit log |

## Datasets (included)

| Model | Location |
|-------|----------|
| General | `XGBClassifier/General/Training.csv` |
| Heart | `Heart/heart.csv` |
| Kidney | `Kidney/kidney_disease.csv` |
| Diabetes | `Diabeties/DiaData.csv` |

## Interview talking points

- Decoupled UI from ML via FastAPI (scalable, mobile-ready)
- SQLAlchemy DB for users, predictions, model versions
- MLflow tracks experiments and versions models
- SHAP explains predictions for trust and compliance discussions
- Structured logging enables ELK/Grafana integration later

## Resume bullet

Built a production-style healthcare ML platform with FastAPI, MLflow model versioning, SHAP explainability, SQLAlchemy persistence, and a Streamlit dashboard for multi-disease risk screening.
