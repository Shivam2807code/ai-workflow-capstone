# IBM AI Workflow: AI in Production Capstone Project

End-to-end machine learning revenue forecasting solution built with automated data ingestion, multi-model comparison, performance monitoring, isolated unit testing, REST API serving, and Docker containerization.

## Project Structure

```text
ai-workflow-capstone/
├── Dockerfile
├── requirements.txt
├── run-tests.py
├── data/
│   └── sample_transactions.json
├── logs/
├── models/
├── notebooks/
│   └── eda_and_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── ingest.py
│   ├── model.py
│   └── app.py
└── tests/
    ├── __init__.py
    ├── test_api.py
    ├── test_model.py
    └── test_logging.py
```

## Quickstart

### 1. Run All Unit Tests (Single Script)
```bash
python run-tests.py
```

### 2. Ingest Data & Train Initial Model
```bash
python -m src.ingest
python -c "from src.model import train_and_select_model; print(train_and_select_model())"
```

### 3. Build & Run Docker Container
```bash
docker build -t ai-workflow-capstone .
docker run -p 8080:8080 ai-workflow-capstone
```

### 4. API Endpoints
- **Health Check:** `GET /health`
- **Train Model:** `POST /train`
- **Predict Revenue (All Countries):** `GET /predict?country=all`
- **Predict Revenue (Specific Country):**
  ```bash
  curl -X POST http://localhost:8080/predict \
    -H "Content-Type: application/json" \
    -d '{"country": "United Kingdom", "lag_7d": 1200, "lag_14d": 2500, "lag_30d": 5400, "views": 650}'
  ```
