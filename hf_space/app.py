"""
Application Gradio pour Hugging Face Spaces.
Prédit la température du lendemain à partir des conditions actuelles.
"""
import gradio as gr
import joblib
import numpy as np

bundle = joblib.load("model.pkl")
model = bundle["model"]
model_name = bundle["name"]


def predict(temperature, humidity, pressure, wind_speed, visibility):
    X = np.array([[temperature, humidity, pressure, wind_speed, visibility]])
    pred = float(model.predict(X)[0])
    return (
        f"🌡️ **Température prédite du lendemain : {pred:.2f} °C**\n\n"
        f"🤖 Modèle utilisé : `{model_name}`"
    )


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(-20, 50, value=25, label="Température actuelle (°C)"),
        gr.Slider(0, 100, value=65, label="Humidité (%)"),
        gr.Slider(950, 1050, value=1013, label="Pression (millibars)"),
        gr.Slider(0, 60, value=12, label="Vitesse du vent (km/h)"),
        gr.Slider(0, 20, value=10, label="Visibilité (km)"),
    ],
    outputs=gr.Markdown(label="Prédiction"),
    title="🌦️ Prédiction Météorologique — IA MLOps",
    description=(
        "Système intelligent de prédiction de la température du lendemain "
        "basé sur un modèle Random Forest entraîné avec Scikit-learn."
    ),
    examples=[
        [25, 65, 1013, 12, 10],
        [10, 80, 1005, 25, 5],
        [35, 30, 1020, 5, 18],
    ],
)

if __name__ == "__main__":
    demo.launch()