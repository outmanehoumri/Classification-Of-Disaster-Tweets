"""
app.py — API FastAPI pour la classification de tweets catastrophe/non-catastrophe.

Endpoints :
  POST /predict  → Reçoit un tweet, retourne prediction + confidence + label
  GET  /health   → Vérifie que le service tourne
"""

import sys
import time

# Fix encodage Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import load_model, predict
from advanced_features import advanced_pipeline


# ─────────────────────────────────────────
# LIFESPAN (chargement du modèle au démarrage)
# ─────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois au démarrage de l'API."""
    print("\n" + "=" * 55)
    print("🚀 Démarrage de l'API Disaster Tweets")
    print("=" * 55)
    load_model()
    print("✅ API prête à recevoir des requêtes !\n")
    yield
    print("\n🛑 Arrêt de l'API.")


# ─────────────────────────────────────────
# APPLICATION FASTAPI
# ─────────────────────────────────────────
app = FastAPI(
    title="Disaster Tweets API",
    description=(
        "API de classification de tweets en catastrophe / non-catastrophe "
        "utilisant BERTweet fine-tuné."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS (permet les appels depuis un navigateur)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# SCHÉMAS Pydantic
# ─────────────────────────────────────────
class TweetRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Le texte du tweet à analyser.",
        examples=["Earthquake hits city"],
    )


class PredictionResponse(BaseModel):
    prediction: int = Field(description="0 = Non-Catastrophe, 1 = Catastrophe")
    confidence: float = Field(description="Probabilité de la classe prédite (0-1)")
    label: str = Field(description="Texte explicatif de la prédiction")
    original_text: str = Field(default="")
    translated_text: str = Field(default="")
    noise_report: dict = Field(default={})
    xai_explanation: list = Field(default=[])


class HealthResponse(BaseModel):
    status: str = "ok"


# ─────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict_tweet(request: TweetRequest):
    """
    Reçoit un tweet et retourne la prédiction :
    catastrophe (1) ou non-catastrophe (0), avec la confiance.
    """
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Le texte du tweet ne peut pas être vide.")

    try:
        start = time.perf_counter()
        
        # 1. Multilingue : Traduction en Anglais
        translated_text = advanced_pipeline.translate_to_english(text)
        
        # 2. Gestion du Bruit : Fake News, Sarcasme, Spam
        noise_report = advanced_pipeline.analyze_noise(translated_text)
        
        # 3. Prédiction classique du modèle
        result = predict(translated_text)
        
        # 4. XAI (Explicabilité) avec LIME
        # On définit une fonction wrap qui prend une liste de textes et retourne les probabilités
        def predict_proba_wrap(texts):
            import numpy as np
            probas = []
            for t in texts:
                res = predict(t)
                p1 = res['confidence'] if res['prediction'] == 1 else 1 - res['confidence']
                p0 = 1 - p1
                probas.append([p0, p1])
            return np.array(probas)
            
        xai_explanation = advanced_pipeline.explain_prediction(translated_text, predict_proba_wrap)
        
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"  ⚡ Inférence en {elapsed_ms:.0f}ms — {result['label']} ({result['confidence']:.2%})")
        
        # Ajout des nouvelles features à la réponse
        result['original_text'] = text
        result['translated_text'] = translated_text
        result['noise_report'] = noise_report
        result['xai_explanation'] = xai_explanation
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur d'inférence : {str(e)}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Vérifie que le service tourne correctement."""
    return {"status": "ok"}


# ─────────────────────────────────────────
# LANCEMENT DIRECT (python app.py)
# ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
