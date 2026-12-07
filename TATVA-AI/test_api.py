import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from app.server import app, FEATURES


@pytest.fixture()
def client():
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def sample_values(client):
    response = client.get("/api/sample")
    assert response.status_code == 200
    return response.get_json()["values"]


def test_health_and_schema(client):
    assert client.get("/healthz").get_json()["status"] == "ok"
    schema = client.get("/api/schema").get_json()
    assert schema["features"] == FEATURES
    assert len(schema["features"]) == 9


def test_prediction_and_pdf_report(client):
    response = client.post("/api/predict", json=sample_values(client))
    assert response.status_code == 200
    prediction = response.get_json()
    assert "models" in prediction and prediction["fingerprint"]
    pdf = client.get(f"/api/report/{prediction['id']}.pdf")
    assert pdf.status_code == 200
    assert pdf.mimetype == "application/pdf"
    assert pdf.data.startswith(b"%PDF")


def test_prediction_rejects_non_numeric_value(client):
    values = sample_values(client)
    values["ph"] = "not-a-number"
    response = client.post("/api/predict", json=values)
    assert response.status_code == 400
    assert "ph" in response.get_json()["errors"]


def test_batch_rejects_non_numeric_values(client):
    values = sample_values(client)
    values["Hardness"] = "not-a-number"
    csv_text = ",".join(FEATURES) + "\n" + ",".join(str(values[col]) for col in FEATURES)
    response = client.post(
        "/api/batch",
        data={"file": (io.BytesIO(csv_text.encode()), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "non-numeric" in response.get_json()["error"]


def test_batch_accepts_partial_measurements_and_rejects_empty_rows(client):
    values = sample_values(client)
    values[FEATURES[0]] = ""
    csv_text = ",".join(FEATURES) + "\n" + ",".join(str(values[col]) for col in FEATURES)
    response = client.post(
        "/api/batch",
        data={"file": (io.BytesIO(csv_text.encode()), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.get_json()["with_missing"] == 1

    empty_csv = ",".join(FEATURES) + "\n" + ",".join([""] * len(FEATURES))
    rejected = client.post(
        "/api/batch",
        data={"file": (io.BytesIO(empty_csv.encode()), "empty.csv")},
        content_type="multipart/form-data",
    )
    assert rejected.status_code == 400
