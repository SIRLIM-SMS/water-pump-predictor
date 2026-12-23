from fastapi.testclient import TestClient

from pump_predictor.api import app

client = TestClient(app)

VALID_LABELS = {"functional", "functional needs repair", "non functional"}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_valid_response():
    response = client.post("/predict", json={"region": "Iringa", "quantity": "enough"})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in VALID_LABELS
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6


def test_unknown_region_is_rejected():
    response = client.post("/predict", json={"region": "Atlantis"})
    assert response.status_code == 422


def test_invalid_construction_year_is_rejected():
    response = client.post("/predict", json={"construction_year": 1800})
    assert response.status_code == 422


def test_invalid_category_is_rejected():
    response = client.post("/predict", json={"quantity": "banana"})
    assert response.status_code == 422
    assert "banana" in response.json()["detail"]


def test_every_valid_quantity_is_accepted():
    for word in ["dry", "enough", "insufficient", "seasonal", "unknown"]:
        response = client.post("/predict", json={"quantity": word})
        assert response.status_code == 200