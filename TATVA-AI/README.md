# TATVA AI

**An Intelligent and Explainable Machine Learning Framework for Water Potability Prediction**

Understand Your Water. Decode Its Quality.

## Run locally

Python 3.12 is recommended. From this directory:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m app.server
```

Open http://127.0.0.1:5000. For a production-like local run:

```bash
gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:8000 app.server:app
```

## Verify

```bash
python scripts/verify_artifacts.py
pytest -q
```

## Render deployment

The repository-root `render.yaml` configures a Python web service using this directory as its root. Render builds the pinned model dependencies and starts Gunicorn. The health-check endpoint is `/healthz`.

## API endpoints

- `GET /` — web application
- `GET /healthz` — readiness check
- `GET /api/schema`, `/api/sample`, `/api/overview`, `/api/analytics`, `/api/models`, `/api/history`
- `POST /api/predict` — single-sample prediction
- `POST /api/batch` — CSV batch prediction (maximum 5 MB and 5,000 rows)
- `GET /api/report/{prediction_id}.pdf` — downloadable PDF for an in-memory prediction

Prediction history is stored in process memory and resets on restart. It is not a durable user database.

## Model limitations and responsible use

The project compares Logistic Regression, Decision Tree and Random Forest pipelines. Its saved model scores are modest and the Random Forest shows a substantial train/test F1 gap. Feature influence describes model sensitivity, not causation. The dataset does not measure several important contaminants and its provenance/labeling process is not fully documented.

**TATVA AI provides machine-learning-based predictions using historical water-quality data. Results are intended for educational and analytical purposes only and must not be used as a substitute for certified laboratory testing or official drinking-water safety assessment.**
