
from pathlib import Path

import json
import os
import urllib.error
import urllib.request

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
# CONNEXION A GOOGLE GEMINI
# ============================================================

GEMINI_MODEL = "gemini-3.1-flash-lite"

def gemini_generate(prompt):
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("La clé API Gemini n'est pas configurée.")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{GEMINI_MODEL}:generateContent"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))

        candidates = result.get("candidates", [])

        if not candidates:
            raise RuntimeError("Gemini n'a retourné aucune réponse.")

        parts = candidates[0].get("content", {}).get("parts", [])
        answer = "\n".join(
            part.get("text", "")
            for part in parts
            if part.get("text")
        )

        if not answer:
            raise RuntimeError("La réponse de Gemini est vide.")

        return answer

    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Erreur HTTP Gemini : {error.code}."
        ) from None

    except TimeoutError:
        raise RuntimeError(
            "Gemini n'a pas répondu dans les 90 secondes. Réessaie."
        ) from None

    except urllib.error.URLError:
        raise RuntimeError(
            "Impossible de contacter le service Gemini."
        ) from None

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
# ============================================================
# ANALYSE AUTOMATIQUE DE LA PREDICTION PAR GEMINI
# ============================================================

def analyze_weather(
    temperature,
    humidity,
    pressure,
    wind_speed,
    visibility,
    prediction
):
    prompt = f"""
Tu es un assistant spécialisé en météorologie.

Analyse les données suivantes :

- Température actuelle : {temperature} °C
- Humidité : {humidity} %
- Pression atmosphérique : {pressure} millibars
- Vitesse du vent : {wind_speed} km/h
- Visibilité : {visibility} km

La température prévue pour le lendemain par notre modèle
Machine Learning RandomForest est de {prediction} °C.

Présente une analyse claire en français avec :
1. Une interprétation de la température prévue.
2. Une analyse des conditions météorologiques renseignées.
3. Les éventuels points de vigilance.
4. Une courte conclusion.

IMPORTANT :
La valeur de {prediction} °C est le résultat officiel du modèle.
Ne la modifie pas et ne prétends pas qu'elle constitue une
certitude météorologique.
Précise que ton analyse est indicative.
"""

    return gemini_generate(prompt)

def gradio_predict(temperature, humidity, pressure, wind_speed, visibility):
    prediction = make_prediction(
        temperature,
        humidity,
        pressure,
        wind_speed,
        visibility
    )

    prediction_text = f"""
## Résultat de la prédiction

# {prediction:.2f} °C

**Température estimée pour le lendemain**

---

Modèle utilisé : `{model_name}`

*Résultat généré à partir des conditions météorologiques renseignées.*
"""

    try:
        analysis = analyze_weather(
            temperature,
            humidity,
            pressure,
            wind_speed,
            visibility,
            prediction
        )

        analysis_text = f"""
### Analyse intelligente par Gemini

{analysis}
"""

    except Exception as error:
        analysis_text = f"""
### Analyse intelligente par Gemini

L'analyse automatique est temporairement indisponible.

Détail : {str(error)}
"""

    return prediction_text, analysis_text

# ============================================================
# CHATBOT CONVERSATIONNEL GEMINI
# ============================================================

def chat_with_gemini(message, history):
    if not message or not message.strip():
        return history or [], ""

    conversation = []

    for item in (history or []):
        role = item.get("role", "")
        content = item.get("content", "")

        if role in ("user", "assistant") and isinstance(content, str):
            conversation.append(f"{role.upper()} : {content}")

    conversation.append(f"USER : {message.strip()}")

    prompt = f"""
Tu es un assistant conversationnel spécialisé en météorologie
et en prévision météorologique.

Réponds toujours en français, de manière claire, pédagogique
et utile.

Tu peux expliquer les phénomènes météorologiques, interpréter
les paramètres météo et aider à comprendre les prévisions.

Ne prétends pas disposer de données météorologiques en temps réel
si elles ne sont pas fournies.

Voici l'historique de la conversation :

{chr(10).join(conversation)}

Réponds au dernier message de l'utilisateur en tenant compte
du contexte précédent.
"""

    try:
        answer = gemini_generate(prompt)

    except Exception:
        answer = (
            "Désolé, je ne peux pas contacter Gemini actuellement. "
            "Vérifie la connexion et la configuration de l'API."
        )

    updated_history = list(history or [])
    updated_history.append({"role": "user", "content": message})
    updated_history.append({"role": "assistant", "content": answer})

    return updated_history, ""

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

            analysis_output = gr.Markdown(
                """
                ### Analyse intelligente par Gemini

                L'analyse des conditions météorologiques apparaîtra ici
                après chaque prédiction.
                """,
                elem_classes="input-card"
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

    # ========================================================
    # CHATBOT METEOROLOGIQUE GEMINI
    # ========================================================

    with gr.Accordion("Assistant météorologique Gemini", open=True):

        gr.Markdown(
            "### Discutez avec votre assistant météo",
            elem_classes="section-title"
        )

        chatbot = gr.Chatbot(
            label="Conversation avec Gemini",
            height=350,
            placeholder="Posez vos questions sur la météorologie..."
        )

        with gr.Row():
            chat_input = gr.Textbox(
                placeholder="Exemple : Pourquoi la pression atmosphérique est-elle importante ?",
                show_label=False,
                scale=5
            )

            chat_button = gr.Button(
                "Envoyer",
                variant="primary",
                scale=1
            )

        chat_button.click(
            fn=chat_with_gemini,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input]
        )

        chat_input.submit(
            fn=chat_with_gemini,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input]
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
       outputs=[
            prediction_output,
            analysis_output
        ]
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

app = gr.mount_gradio_app(
    api,
    demo,
    path="/ui",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=custom_css
)
