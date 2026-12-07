"""TATVA AI backend: serves the web UI and real model APIs (no mocked data)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tatva.config import FEATURES, TARGET, DISPLAY_NAMES

META = json.loads((ROOT / "models/model_metadata.json").read_text())
MODELS = {n: joblib.load(ROOT / b["file"]) for n, b in META["models"].items()}
DF = pd.read_csv(ROOT / "data/water_potability.csv")
TEST = pd.read_csv(ROOT / "data/processed/test.csv")
PRESETS = json.loads((ROOT / "models/presets.json").read_text())
SEL, REF, HISTORY = META["selected_model"], META["feature_reference"], []
app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="")
err = lambda msg, code=400, **k: (jsonify(error=msg, **k), code)

def parse_row(d):
    vals, errs = {}, {}
    for c in FEATURES:
        v = d.get(c)
        if v in (None, ""): vals[c] = np.nan; continue
        try: x = float(v)
        except (TypeError, ValueError): errs[c] = "Enter a number"; continue
        hi = 14 if c == "ph" else REF[c]["max"] * 3
        if not np.isfinite(x) or x < 0 or x > hi: errs[c] = f"Must be between 0 and {hi:.4g}"; continue
        vals[c] = x
    if not errs and all(pd.isna(v) for v in vals.values()): errs["_"] = "Enter at least one measurement"
    return vals, errs

def analyze(vals):
    X = pd.DataFrame([vals])[FEATURES]
    res = {}
    for n, m in MODELS.items():
        p = float(m.predict_proba(X)[0, 1]); res[n] = {"name": DISPLAY_NAMES[n], "probability": p, "label": int(p >= .5)}
    base, contrib = res[SEL]["probability"], {}
    for c in FEATURES:  # occlusion: blank one feature (pipeline imputes the training median) and measure the score change
        if pd.isna(vals[c]): contrib[c] = 0.0; continue
        X2 = X.copy(); X2[c] = np.nan
        contrib[c] = base - float(MODELS[SEL].predict_proba(X2)[0, 1])
    params = []
    for c in FEATURES:
        r, v = REF[c], vals[c]
        params.append({"feature": c, "label": r["label"], "unit": r["unit"], "value": None if pd.isna(v) else v, "missing": bool(pd.isna(v)),
                       "typical": [r["p05"], r["p95"]], "flag": "missing" if pd.isna(v) else "low" if v < r["p05"] else "high" if v > r["p95"] else "typical"})
    fp = hashlib.sha1(json.dumps([None if pd.isna(vals[c]) else round(vals[c], 6) for c in FEATURES]).encode()).hexdigest()[:10].upper()
    out = {"selected": SEL, "selected_name": DISPLAY_NAMES[SEL], "models": res, "result": res[SEL], "fingerprint": fp, "params": params,
           "contributions": contrib, "n_missing": int(sum(p["missing"] for p in params)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "values": {c: (None if pd.isna(v) else v) for c, v in vals.items()}}
    out["id"] = len(HISTORY) + 1
    return out

@app.get("/")
def index(): return app.send_static_file("index.html")

@app.get("/api/schema")
def schema(): return jsonify(features=FEATURES, reference=REF, presets=PRESETS, selected=SEL, models={n: DISPLAY_NAMES[n] for n in MODELS})

@app.get("/api/sample")
def sample():
    r = TEST.sample(1).iloc[0]
    return jsonify(row_id=int(r["row_id"]), actual=int(r[TARGET]), values={c: (None if pd.isna(r[c]) else float(r[c])) for c in FEATURES})

@app.post("/api/predict")
def predict():
    vals, errs = parse_row(request.get_json(silent=True) or {})
    if errs: return err("Validation failed", errors=errs)
    out = analyze(vals); HISTORY.append(out)
    return jsonify(out)

@app.get("/api/history")
def history(): return jsonify(history=HISTORY[::-1])

@app.get("/api/overview")
def overview():
    ds, sel = META["dataset"], META["models"][SEL]
    return jsonify(dataset=ds, selected=SEL, selected_name=DISPLAY_NAMES[SEL], selected_test=sel["test"], split=META["split"],
                   models={n: {"name": DISPLAY_NAMES[n], "test": b["test"], "cv_f1": b["cv"]["f1"]["mean"]} for n, b in META["models"].items()},
                   baseline=META["baselines_test"], importance=sel["permutation_importance_test_f1"],
                   history=[{"id": h["id"], "p": h["result"]["probability"], "label": h["result"]["label"], "time": h["time"]} for h in HISTORY[-20:]])

@app.get("/api/analytics")
def analytics():
    hist = {}
    for c in FEATURES:
        s = DF[c].dropna(); edges = np.histogram_bin_edges(s, bins=16)
        hist[c] = {"edges": edges.tolist(), **{k: np.histogram(DF.loc[DF[TARGET] == v, c].dropna(), bins=edges)[0].tolist() for k, v in (("non", 0), ("pot", 1))}}
    cols = FEATURES + [TARGET]
    return jsonify(hist=hist, corr={"labels": cols, "matrix": DF[cols].corr().round(4).values.tolist()}, reference=REF,
                   missing={c: int(DF[c].isna().sum()) for c in FEATURES}, rows=len(DF), rows_any_missing=META["dataset"]["rows_with_any_missing"])

@app.get("/api/models")
def models():
    return jsonify(selected=SEL, models={n: {k: b[k] for k in ("display_name", "best_params", "cv", "test", "train", "test_bootstrap_95ci", "confusion_matrix_test", "permutation_importance_test_f1", "sha256", "standardised_coefficients", "impurity_importance") if k in b} for n, b in META["models"].items()},
                   baselines=META["baselines_test"], defaults=META["default_hyperparameter_models_test"], sensitivity=META["sensitivity_imputation"],
                   criterion=META["selection_criterion"], env=META["environment"], dataset=META["dataset"])

@app.post("/api/batch")
def batch():
    f = request.files.get("file")
    if not f: return err("Attach a CSV file")
    try: d = pd.read_csv(f.stream)
    except Exception: return err("Could not read the file as CSV")
    miss = [c for c in FEATURES if c not in d.columns]
    if miss: return err(f"Missing required columns: {', '.join(miss)}")
    if len(d) == 0 or len(d) > 5000: return err("File must contain 1 to 5000 rows")
    X = d[FEATURES].apply(pd.to_numeric, errors="coerce")
    p = MODELS[SEL].predict_proba(X)[:, 1]
    rows = [{"row": i + 1, "probability": float(p[i]), "label": int(p[i] >= .5), "n_missing": int(X.iloc[i].isna().sum()), **{c: (None if pd.isna(X.iloc[i][c]) else float(X.iloc[i][c])) for c in FEATURES}} for i in range(len(X))]
    return jsonify(model=DISPLAY_NAMES[SEL], rows=rows, n=len(rows), potable=int((p >= .5).sum()), with_missing=int((X.isna().any(axis=1)).sum()),
                   actual_available="Potability" in d.columns and bool(d["Potability"].isin([0, 1]).all()),
                   actual=d["Potability"].tolist() if "Potability" in d.columns else None)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
