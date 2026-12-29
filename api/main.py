"""
API de prédiction météorologique.
Endpoint : POST /predict
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
from pathlib import Path

MODEL_PATH = Path("models/model.pkl")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
model_name = bundle["name"]

app = FastAPI(
    title="Weather Prediction API",
    description="Prédit la température du lendemain à partir des conditions actuelles.",
    version="1.0",
)


class WeatherInput(BaseModel):
    temperature: float = Field(..., example=25.0, description="Température actuelle (°C)")
    humidity: float = Field(..., example=65.0, description="Humidité (%)")
    pressure: float = Field(..., example=1013.0, description="Pression (millibars)")
    wind_speed: float = Field(..., example=12.0, description="Vitesse du vent (km/h)")
    visibility: float = Field(..., example=10.0, description="Visibilité (km)")


class WeatherOutput(BaseModel):
    predicted_temperature: float
    model: str


@app.get("/")
def root():
    return {"message": "Weather Prediction API", "model": model_name}


@app.post("/predict", response_model=WeatherOutput)
def predict(data: WeatherInput):
    features = [[
        data.temperature,
        data.humidity,
        data.pressure,
        data.wind_speed,
        data.visibility,
    ]]
    pred = float(model.predict(features)[0])
    return WeatherOutput(predicted_temperature=round(pred, 2), model=model_name)