import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from pathlib import Path

import joblib
import pytest
from sklearn.dummy import DummyRegressor

# Préparer un modèle temporaire uniquement si le vrai modèle est absent.
# Cela permet aux tests de fonctionner aussi sur GitHub Actions.
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.pkl"

if not MODEL_PATH.exists():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    test_model = DummyRegressor(strategy="constant", constant=20.0)
    test_model.fit([[0, 0, 0, 0, 0]], [20.0])

    joblib.dump(
        {
            "model": test_model,
            "features": [
                "temperature",
                "humidity",
                "pressure",
                "wind_speed",
                "visibility",
            ],
            "name": "TestModel",
        },
        MODEL_PATH,
    )

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()
    assert data["message"] == "Weather Prediction API"
    assert "model" in data


def test_predict_endpoint():
    payload = {
        "temperature": 25.0,
        "humidity": 65.0,
        "pressure": 1013.0,
        "wind_speed": 12.0,
        "visibility": 10.0,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()
    assert "predicted_temperature" in data
    assert isinstance(data["predicted_temperature"], (int, float))
    assert "model" in data


def test_predict_rejects_missing_fields():
    payload = {
        "temperature": 25.0,
        "humidity": 65.0,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

