
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field


# ============================================================
# CHARGEMENT DU MODELE
# ============================================================

MODEL_PATH = Path(__file__).parent / "model.pkl"
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
model_name = bundle["name"]


# ============================================================
# API FASTAPI
# ============================================================

api = FastAPI(
    title="Weather Prediction API",
    description="API de prédiction de la température du lendemain.",
    version="1.0"
)


class WeatherInput(BaseModel):
    temperature: float = Field(
        ...,
        description="Température actuelle (°C)",
        json_schema_extra={"example": 25.0}
    )
    humidity: float = Field(
        ...,
        description="Humidité (%)",
        json_schema_extra={"example": 65.0}
    )
    pressure: float = Field(
        ...,
        description="Pression (millibars)",
        json_schema_extra={"example": 1013.0}
    )
    wind_speed: float = Field(
        ...,
        description="Vitesse du vent (km/h)",
        json_schema_extra={"example": 12.0}
    )
    visibility: float = Field(
        ...,
        description="Visibilité (km)",
        json_schema_extra={"example": 10.0}
    )


class WeatherOutput(BaseModel):
    predicted_temperature: float
    model: str


def make_prediction(temperature, humidity, pressure, wind_speed, visibility):
    features = [[temperature, humidity, pressure, wind_speed, visibility]]
    prediction = float(model.predict(np.array(features))[0])
    return round(prediction, 2)


# ============================================================
# PAGE D'ACCUEIL : REDIRECTION VERS GRADIO
# ============================================================

@api.get("/")
def root():
    return RedirectResponse(url="/ui", status_code=307)


# ============================================================
# ENDPOINT DE PREDICTION
# ============================================================

@api.post("/predict", response_model=WeatherOutput)
def predict(data: WeatherInput):
    prediction = make_prediction(
        data.temperature,
        data.humidity,
        data.pressure,
        data.wind_speed,
        data.visibility
    )

    return WeatherOutput(
        predicted_temperature=prediction,
        model=model_name
    )


# ============================================================
# INTERFACE GRADIO
# ============================================================

def gradio_predict(temperature, humidity, pressure, wind_speed, visibility):
    prediction = make_prediction(
        temperature,
        humidity,
        pressure,
        wind_speed,
        visibility
    )

    return f"""
## Résultat de la prédiction

# {prediction:.2f} °C

**Température estimée pour le lendemain**

---

Modèle utilisé : `{model_name}`

*Résultat généré à partir des conditions météorologiques renseignées.*
"""


# ============================================================
# PERSONNALISATION VISUELLE
# ============================================================

custom_css = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

#main-header {
    text-align: center;
    padding: 30px 20px 22px 20px;
    border-bottom: 1px solid #e5eaf1;
    margin-bottom: 24px;
}

#main-header h1 {
    color: #173b68;
    font-size: 30px;
    font-weight: 700;
    margin-bottom: 10px;
}

#main-header p {
    color: #64748b;
    font-size: 15px;
}

.section-title {
    color: #173b68;
    font-size: 18px;
    font-weight: 650;
    margin-bottom: 12px;
}

.input-card {
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    background: #ffffff !important;
    padding: 18px !important;
}

#predict-button {
    background: #2563eb !important;
    color: white !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    min-height: 46px;
    transition: background 0.2s ease;
}

#predict-button:hover {
    background: #1d4ed8 !important;
}

#prediction-result {
    background: #f8fafc;
    border: 1px solid #dbe5f1;
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 22px;
    min-height: 190px;
}

#prediction-result h2 {
    color: #173b68;
    font-size: 20px;
}

#prediction-result h1 {
    color: #2563eb;
    font-size: 38px;
    font-weight: 750;
    margin: 14px 0;
}

.footer-text {
    color: #94a3b8;
    text-align: center;
    font-size: 12px;
    padding: 22px 0 10px 0;
}

footer {
    display: none !important;
}
"""


# ============================================================
# CONSTRUCTION DE L'INTERFACE
# ============================================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="Weather Prediction System"
) as demo:

    gr.HTML(
        """
        <div id="main-header">
            <h1>Weather Prediction System</h1>
            <p>
                Système intelligent de prévision météorologique
                basé sur le Machine Learning.
            </p>
        </div>
        """
    )

    with gr.Row(equal_height=False):

        # Paramètres météorologiques
        with gr.Column(scale=3):

            gr.Markdown(
                "### Conditions météorologiques",
                elem_classes="section-title"
            )

            with gr.Group(elem_classes="input-card"):

                with gr.Row():
                    temperature = gr.Slider(
                        minimum=-20,
                        maximum=50,
                        value=25,
                        label="Température actuelle (°C)"
                    )

                    humidity = gr.Slider(
                        minimum=0,
                        maximum=100,
                        value=65,
                        label="Humidité (%)"
                    )

                with gr.Row():
                    pressure = gr.Slider(
                        minimum=950,
                        maximum=1050,
                        value=1013,
                        label="Pression atmosphérique (millibars)"
                    )

                    wind_speed = gr.Slider(
                        minimum=0,
                        maximum=60,
                        value=12,
                        label="Vitesse du vent (km/h)"
                    )

                visibility = gr.Slider(
                    minimum=0,
                    maximum=20,
                    value=10,
                    label="Visibilité (km)"
                )

            predict_button = gr.Button(
                "Lancer la prédiction",
                variant="primary",
                elem_id="predict-button"
            )

        # Résultat
        with gr.Column(scale=2):

            gr.Markdown(
                "### Résultat",
                elem_classes="section-title"
            )

            prediction_output = gr.Markdown(
                """
                ## En attente de prédiction

                Renseignez les conditions météorologiques,
                puis cliquez sur le bouton pour obtenir
                une estimation de la température du lendemain.
                """,
                elem_id="prediction-result"
            )

    # Exemples prédéfinis
    with gr.Accordion("Exemples de conditions météorologiques", open=False):

        gr.Examples(
            examples=[
                [25, 65, 1013, 12, 10],
                [10, 80, 1005, 25, 5],
                [35, 30, 1020, 5, 18]
            ],
            inputs=[
                temperature,
                humidity,
                pressure,
                wind_speed,
                visibility
            ]
        )

    predict_button.click(
        fn=gradio_predict,
        inputs=[
            temperature,
            humidity,
            pressure,
            wind_speed,
            visibility
        ],
        outputs=prediction_output
    )

    gr.HTML(
        """
        <div class="footer-text">
            Weather Prediction System |
            Machine Learning |
            Modèle Random Forest
        </div>
        """
    )


# ============================================================
# INTEGRATION FASTAPI + GRADIO
# ============================================================

app = gr.mount_gradio_app(api, demo, path="/ui")
