"""TATVA AI backend: serves the web UI and real model APIs."""
import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tatva.config import FEATURES, TARGET, DISPLAY_NAMES

META = json.loads((ROOT / "models/model_metadata.json").read_text())
MODELS = {n: joblib.load(ROOT / b["file"]) for n, b in META["models"].items()}
DF = pd.read_csv(ROOT / "data/water_potability.csv")
TEST = pd.read_csv(ROOT / "data/processed/test.csv")
PRESETS = json.loads((ROOT / "models/presets.json").read_text())
SEL, REF, HISTORY = META["selected_model"], META["feature_reference"], []
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_BATCH_ROWS = 5000

app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def err(msg, code=400, **extra):
    return jsonify(error=msg, **extra), code


def parse_row(data):
    vals, errors = {}, {}
    for col in FEATURES:
        value = data.get(col)
        if value is None or (isinstance(value, str) and not value.strip()):
            vals[col] = np.nan
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors[col] = "Enter a number"
            continue
        upper = 14 if col == "ph" else REF[col]["max"] * 3
        if not np.isfinite(number) or number < 0 or number > upper:
            errors[col] = f"Must be between 0 and {upper:.4g}"
            continue
        vals[col] = number
    if not errors and all(pd.isna(value) for value in vals.values()):
        errors["_"] = "Enter at least one measurement"
    return vals, errors


def analyze(values):
    features = pd.DataFrame([values])[FEATURES]
    model_results = {}
    for name, model in MODELS.items():
        probability = float(model.predict_proba(features)[0, 1])
        model_results[name] = {
            "name": DISPLAY_NAMES[name],
            "probability": probability,
            "label": int(probability >= 0.5),
        }

    baseline = model_results[SEL]["probability"]
    contributions = {}
    for col in FEATURES:
        if pd.isna(values[col]):
            contributions[col] = 0.0
            continue
        occluded = features.copy()
        occluded[col] = np.nan
        contributions[col] = baseline - float(MODELS[SEL].predict_proba(occluded)[0, 1])

    params = []
    for col in FEATURES:
        reference, value = REF[col], values[col]
        params.append({
            "feature": col,
            "label": reference["label"],
            "unit": reference["unit"],
            "value": None if pd.isna(value) else value,
            "missing": bool(pd.isna(value)),
            "typical": [reference["p05"], reference["p95"]],
            "flag": "missing" if pd.isna(value) else
                    "low" if value < reference["p05"] else
                    "high" if value > reference["p95"] else "typical",
        })

    fingerprint = hashlib.sha1(json.dumps([
        None if pd.isna(values[col]) else round(values[col], 6) for col in FEATURES
    ]).encode()).hexdigest()[:10].upper()
    result = {
        "selected": SEL,
        "selected_name": DISPLAY_NAMES[SEL],
        "models": model_results,
        "result": model_results[SEL],
        "fingerprint": fingerprint,
        "params": params,
        "contributions": contributions,
        "n_missing": int(sum(item["missing"] for item in params)),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "values": {col: None if pd.isna(value) else value for col, value in values.items()},
        "id": len(HISTORY) + 1,
    }
    return result


@app.get("/healthz")
def health():
    return jsonify(status="ok", service="tatva-ai")


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/schema")
def schema():
    return jsonify(
        features=FEATURES,
        reference=REF,
        presets=PRESETS,
        selected=SEL,
        models={name: DISPLAY_NAMES[name] for name in MODELS},
    )


@app.get("/api/sample")
def sample():
    row = TEST.sample(1).iloc[0]
    return jsonify(
        row_id=int(row["row_id"]),
        actual=int(row[TARGET]),
        values={col: None if pd.isna(row[col]) else float(row[col]) for col in FEATURES},
    )


@app.post("/api/predict")
def predict():
    values, errors = parse_row(request.get_json(silent=True) or {})
    if errors:
        return err("Validation failed", errors=errors)
    result = analyze(values)
    HISTORY.append(result)
    return jsonify(result)


@app.get("/api/history")
def history():
    return jsonify(history=HISTORY[::-1])


@app.get("/api/report/<int:prediction_id>.pdf")
def download_report(prediction_id):
    record = next((item for item in HISTORY if item["id"] == prediction_id), None)
    if record is None:
        return err("Report not found. Run the analysis again; history is session-memory only.", 404)

    # Imported only when a PDF is requested so API startup stays lightweight.
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("TATVA AI — Water Analysis Report", styles["Title"]),
        Paragraph(
            f"Generated: {record['time']} | Sample fingerprint: {record['fingerprint']}<br/>"
            f"Model: {record['selected_name']}", styles["BodyText"],
        ),
        Spacer(1, 8 * mm),
        Paragraph(
            f"Prediction: <b>{'Potable' if record['result']['label'] else 'Non-potable'}</b> "
            f"(model score: {record['result']['probability']:.1%})",
            styles["Heading2"],
        ),
        Spacer(1, 4 * mm),
    ]
    rows = [["Parameter", "Value", "Typical (5–95%)", "Status", "Score change"]]
    for item in record["params"]:
        value = "Blank (imputed)" if item["missing"] else f"{item['value']:.3f}"
        rows.append([
            f"{item['label']} ({item['unit']})",
            value,
            f"{item['typical'][0]:.2f} – {item['typical'][1]:.2f}",
            item["flag"],
            f"{record['contributions'][item['feature']]:+.4f}",
        ])
    table = Table(rows, repeatRows=1, colWidths=[42 * mm, 28 * mm, 34 * mm, 22 * mm, 30 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12304A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C7D6")),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EFF5F8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([table, Spacer(1, 6 * mm), Paragraph("Model comparison", styles["Heading2"])])
    for model in record["models"].values():
        story.append(Paragraph(
            f"{model['name']}: {model['probability']:.1%} — "
            f"{'Potable' if model['label'] else 'Non-potable'}",
            styles["BodyText"],
        ))
    if record["n_missing"]:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph(
            f"Warning: {record['n_missing']} field(s) were blank and median-imputed.",
            styles["BodyText"],
        ))
    story.extend([
        Spacer(1, 6 * mm),
        Paragraph(
            "<b>Important limitation:</b> This is a machine-learning screening score for "
            "educational and analytical use. It does not certify drinking-water safety and "
            "must not replace certified laboratory testing or official assessment. "
            "Feature influence indicates model sensitivity, not causation.",
            styles["BodyText"],
        ),
    ])
    document.build(story)
    output.seek(0)
    return send_file(
        output, mimetype="application/pdf", as_attachment=True,
        download_name=f"TATVA-AI-report-{record['id']}-{record['fingerprint']}.pdf",
    )


@app.get("/api/overview")
def overview():
    dataset, selected = META["dataset"], META["models"][SEL]
    return jsonify(
        dataset=dataset,
        selected=SEL,
        selected_name=DISPLAY_NAMES[SEL],
        selected_test=selected["test"],
        split=META["split"],
        models={
            name: {"name": DISPLAY_NAMES[name], "test": block["test"], "cv_f1": block["cv"]["f1"]["mean"]}
            for name, block in META["models"].items()
        },
        baseline=META["baselines_test"],
        importance=selected["permutation_importance_test_f1"],
        history=[
            {"id": item["id"], "p": item["result"]["probability"],
             "label": item["result"]["label"], "time": item["time"]}
            for item in HISTORY[-20:]
        ],
    )


@app.get("/api/analytics")
def analytics():
    histograms = {}
    for col in FEATURES:
        series = DF[col].dropna()
        edges = np.histogram_bin_edges(series, bins=16)
        histograms[col] = {
            "edges": edges.tolist(),
            **{
                key: np.histogram(DF.loc[DF[TARGET] == label, col].dropna(), bins=edges)[0].tolist()
                for key, label in (("non", 0), ("pot", 1))
            },
        }
    columns = FEATURES + [TARGET]
    return jsonify(
        hist=histograms,
        corr={"labels": columns, "matrix": DF[columns].corr().round(4).values.tolist()},
        reference=REF,
        missing={col: int(DF[col].isna().sum()) for col in FEATURES},
        rows=len(DF),
        rows_any_missing=META["dataset"]["rows_with_any_missing"],
    )


@app.get("/api/models")
def models():
    return jsonify(
        selected=SEL,
        models={
            name: {
                key: block[key]
                for key in (
                    "display_name", "best_params", "cv", "test", "train",
                    "test_bootstrap_95ci", "confusion_matrix_test",
                    "permutation_importance_test_f1", "sha256",
                    "standardised_coefficients", "impurity_importance",
                )
                if key in block
            }
            for name, block in META["models"].items()
        },
        baselines=META["baselines_test"],
        defaults=META["default_hyperparameter_models_test"],
        sensitivity=META["sensitivity_imputation"],
        criterion=META["selection_criterion"],
        env=META["environment"],
        dataset=META["dataset"],
    )


@app.post("/api/batch")
def batch():
    uploaded = request.files.get("file")
    if not uploaded:
        return err("Attach a CSV file")
    if uploaded.filename and not uploaded.filename.lower().endswith(".csv"):
        return err("Upload a .csv file")
    try:
        data = pd.read_csv(uploaded.stream)
    except Exception:
        return err("Could not read the file as CSV")
    missing_columns = [col for col in FEATURES if col not in data.columns]
    if missing_columns:
        return err(f"Missing required columns: {', '.join(missing_columns)}")
    if data.empty or len(data) > MAX_BATCH_ROWS:
        return err(f"File must contain 1 to {MAX_BATCH_ROWS} rows")

    numeric = pd.DataFrame(index=data.index)
    for col in FEATURES:
        original = data[col]
        converted = pd.to_numeric(original, errors="coerce")
        nonblank = original.notna() & original.astype(str).str.strip().ne("")
        invalid = nonblank & converted.isna()
        if invalid.any():
            row_number = int(np.flatnonzero(invalid.to_numpy())[0]) + 1
            return err(f"Invalid non-numeric value in '{col}' at CSV row {row_number}")
        finite = converted.notna() & ~np.isfinite(converted)
        upper = 14 if col == "ph" else REF[col]["max"] * 3
        out_of_range = converted.notna() & ((converted < 0) | (converted > upper))
        if finite.any() or out_of_range.any():
            row_number = int(np.flatnonzero((finite | out_of_range).to_numpy())[0]) + 1
            return err(f"Out-of-range or non-finite value in '{col}' at CSV row {row_number}")
        numeric[col] = converted

    all_blank = numeric.isna().all(axis=1)
    if all_blank.any():
        row_number = int(np.flatnonzero(all_blank.to_numpy())[0]) + 1
        return err(f"CSV row {row_number} has no water measurements")
    if "Potability" in data.columns:
        actual = pd.to_numeric(data["Potability"], errors="coerce")
        if actual.isna().any() or not actual.isin([0, 1]).all():
            return err("Optional Potability column must contain only 0 or 1")
        actual_values = actual.astype(int).tolist()
    else:
        actual_values = None

    probabilities = MODELS[SEL].predict_proba(numeric[FEATURES])[:, 1]
    rows = [
        {
            "row": index + 1,
            "probability": float(probabilities[index]),
            "label": int(probabilities[index] >= 0.5),
            "n_missing": int(numeric.iloc[index].isna().sum()),
            **{
                col: None if pd.isna(numeric.iloc[index][col]) else float(numeric.iloc[index][col])
                for col in FEATURES
            },
        }
        for index in range(len(numeric))
    ]
    return jsonify(
        model=DISPLAY_NAMES[SEL],
        rows=rows,
        n=len(rows),
        potable=int((probabilities >= 0.5).sum()),
        with_missing=int(numeric.isna().any(axis=1).sum()),
        actual_available=actual_values is not None,
        actual=actual_values,
    )


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    return err(f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit", 413)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
