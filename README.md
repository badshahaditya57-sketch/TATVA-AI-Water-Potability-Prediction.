# TATVA AI

**An Intelligent and Explainable Machine Learning Framework for Water Potability Prediction**

> Understand Your Water. Decode Its Quality.

TATVA AI is an educational web application that uses supervised machine-learning models to estimate water potability from nine measured water-quality parameters. It combines model comparison, single-sample prediction, explainability, dataset analytics and CSV batch analysis in one interface.

**Live application:** https://tatva-ai-hb4u.onrender.com/  
**Source repository:** https://github.com/badshahaditya57-sketch/TATVA-AI-Water-Potability-Prediction.

---

## Important use limitation

TATVA AI provides machine-learning-based predictions using historical water-quality data. Results are intended for educational and analytical purposes only and **must not be used as a substitute for certified laboratory testing or an official drinking-water safety assessment**. A model prediction does not certify that water is safe or unsafe to drink.

## Project highlights

- Predicts from nine water-quality measurements.
- Compares Logistic Regression, Decision Tree and Random Forest.
- Uses saved preprocessing/model pipelines.
- Provides single-sample prediction and a multi-model comparison.
- Includes model insights and feature-importance visualizations.
- Explores dataset distributions, correlations and missingness.
- Supports CSV batch analysis and downloadable results through the web interface.

## Dataset

The project uses the Water Potability dataset stored at `TATVA-AI/data/water_potability.csv`.

| Property | Value |
|---|---:|
| Records | 3,276 |
| Input features | 9 |
| Target | `Potability` |
| Potable class (1) | 1,278 |
| Non-potable class (0) | 1,998 |

### Input features

| Feature | Description |
|---|---|
| pH | Acidity/alkalinity |
| Hardness | Dissolved calcium and magnesium salts |
| Solids | Total dissolved solids |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic_carbon | Organic carbon measurement |
| Trihalomethanes | Trihalomethanes concentration |
| Turbidity | Water cloudiness measurement |

### Missing data

The dataset contains missing measurements in three features:

| Feature | Missing values |
|---|---:|
| pH | 491 |
| Sulfate | 781 |
| Trihalomethanes | 162 |

A total of 1,265 records contain at least one missing feature value. The model pipelines use median imputation learned from the training data. Preprocessing is included in the saved model pipelines to keep inference consistent with training.

## Machine-learning approach

The project trains and evaluates three supervised classification models:

1. **Logistic Regression**
2. **Decision Tree**
3. **Random Forest**

Model selection uses mean cross-validated F1 on the training data. The selected model recorded in the project metadata is Random Forest. Evaluation metrics below are from the held-out test set.

### Held-out test performance

| Metric | Decision Tree | Logistic Regression | Random Forest |
|---|---:|---:|---:|
| Accuracy | 0.601 | 0.546 | 0.651 |
| Precision | 0.490 | 0.435 | 0.562 |
| Recall | 0.582 | 0.551 | 0.480 |
| F1-score | 0.532 | 0.486 | 0.518 |
| ROC-AUC | 0.630 | 0.552 | 0.664 |
| Cross-validation F1 (mean ± SD) | 0.535 ± 0.04 | 0.420 ± 0.03 | 0.547 ± 0.04 |
| Training F1 | 0.761 | 0.446 | 0.977 |

**Majority-class baseline accuracy:** 0.610.

### Interpreting the results

- Random Forest has the highest held-out accuracy (0.651) and ROC-AUC (0.664) among these three evaluated models.
- Random Forest was selected because it achieved the highest mean cross-validated F1 on the training data.
- Its training F1 (0.977) is substantially higher than its held-out test F1 (0.518), indicating a notable generalisation gap and likely overfitting.
- Decision Tree's held-out F1 (0.532) is slightly higher than Random Forest's (0.518).
- These results are modest; accuracy alone does not describe the trade-offs between precision and recall.

Feature-importance and feature-occlusion displays describe model behaviour on the available data. They do not demonstrate causal relationships.

## Application functionality

The Flask backend serves the web interface and model APIs. The interface includes:

- **Overview:** dataset summary and model performance information.
- **Water Testing Studio:** enter measurements and request a prediction.
- **Explainable AI / Insights:** inspect feature influence and prediction details.
- **Model Laboratory:** compare trained model evaluation results.
- **Analytics Center:** view feature distributions, correlations and missing-value patterns.
- **Batch Analysis:** upload a CSV containing the required feature columns and inspect row-level predictions.

### Batch analysis note

When the original 3,276-row dataset was uploaded for a demonstration, the interface displayed 91.6% agreement with its `Potability` column. This is agreement on the uploaded original dataset, **not independent held-out test accuracy**. It must not be compared directly with or presented as a replacement for the held-out test metrics above.

## Technology stack

- **Python** — application and machine-learning logic
- **Pandas / NumPy / SciPy** — data processing and numerical operations
- **Scikit-learn** — preprocessing, model training and evaluation
- **Flask** — web server and JSON API
- **HTML, CSS and JavaScript** — browser interface
- **Joblib** — saved model pipeline loading
- **GitHub** — source control
- **Render** — public hosting

## Repository structure

The application code and assets are organized under `TATVA-AI/`:

```text
TATVA-AI/
├── app/
│   └── server.py
├── data/
│   ├── water_potability.csv
│   └── processed/
├── models/
│   ├── model_metadata.json
│   └── saved model and preset artifacts
├── reports/
├── src/
├── web/
│   └── index.html
├── notebooks/
└── requirements.txt
```

The repository may contain additional analysis artifacts and reports.

## Run locally

The following commands reflect the current repository layout and Flask application entry point. Run them from the repository root.

### 1. Clone the repository

```bash
git clone "https://github.com/badshahaditya57-sketch/TATVA-AI-Water-Potability-Prediction."
cd "TATVA-AI-Water-Potability-Prediction."
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r TATVA-AI/requirements.txt
```

The saved Joblib model artifacts are scikit-learn-version-sensitive. Use the versions pinned in `TATVA-AI/requirements.txt` when reproducing the supplied model environment.

### 4. Start the Flask application

```bash
python TATVA-AI/app/server.py
```

The development entry point binds to `127.0.0.1:5000`. Open http://127.0.0.1:5000/ in your browser.

## API routes

The Flask application defines these routes:

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Serves the web interface |
| GET | `/api/schema` | Feature schema, reference values, presets and model names |
| GET | `/api/sample` | Returns a sample from the held-out test data |
| POST | `/api/predict` | Validates input measurements and returns model predictions |
| GET | `/api/history` | Returns prediction history held in the running process |
| GET | `/api/overview` | Dataset summary and model overview |
| GET | `/api/analytics` | Feature distributions, correlations and missing-value counts |
| GET | `/api/models` | Model metadata and evaluation information |
| POST | `/api/batch` | Accepts a CSV upload for batch prediction |

Prediction history is maintained in application memory and is therefore not persistent across server restarts.

## Live demo and source code

- **Live application:** https://tatva-ai-hb4u.onrender.com/
- **GitHub repository:** https://github.com/badshahaditya57-sketch/TATVA-AI-Water-Potability-Prediction.

## Limitations

- The models learn from a single historical public dataset and may not generalize to different regions, sources or measurement conditions.
- Test performance is modest and the Random Forest shows a substantial training-to-test F1 gap.
- Missing measurements are imputed by the trained pipeline; imputation does not replace collecting a valid laboratory measurement.
- The application is not a certified water-testing service.
- Feature influence is model-specific and should not be interpreted as causation.
- In-process prediction history is temporary and resets when the server restarts.

## Future improvements

- Evaluate with larger, geographically diverse and independently collected datasets.
- Improve generalisation through systematic tuning, calibration and external validation.
- Communicate prediction uncertainty more clearly.
- Compare results with certified laboratory measurements and applicable regulatory standards.
- Improve persistent storage, monitoring, accessibility and mobile usability.

## Project information

**Project:** TATVA AI  
**Programme:** VOIS AICTE Batch 2 (2026–2027)  
**Student name:** To be added  
**College:** To be added  
**AICTE Student ID:** To be added

---

*For educational and analytical use only. Always rely on certified laboratory testing and official public-health guidance for drinking-water safety decisions.*
