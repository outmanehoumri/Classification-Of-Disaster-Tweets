# 🔥 Disaster Tweets API

API de classification de tweets en **Catastrophe** / **Non-Catastrophe** utilisant **BERTweet** fine-tuné.

## 📁 Structure

```
disaster_tweets_api/
├── requirements.txt      # Dépendances Python
├── download_data.py      # Télécharge train.csv / test.csv depuis Kaggle
├── preprocess.py         # Normalisation BERTweet (URLs, mentions)
├── train.py              # Fine-tuning de BERTweet-base
├── model.py              # Chargement du modèle + fonction predict()
├── app.py                # API FastAPI (endpoints /predict et /health)
├── run.py                # Orchestration complète (1 commande)
└── README.md             # Ce fichier
```

## 🚀 Démarrage rapide

### Option 1 : Tout-en-un
```bash
cd disaster_tweets_api
python run.py
```

### Option 2 : Étape par étape
```bash
pip install -r requirements.txt
python download_data.py
python train.py
python app.py
```

## 📡 Endpoints

### `POST /predict`
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Earthquake hits city"}'
```
Réponse :
```json
{"prediction": 1, "confidence": 0.9021, "label": "Catastrophe"}
```

### `GET /health`
```bash
curl http://localhost:8000/health
```
Réponse : `{"status": "ok"}`

### Swagger UI
Accédez à **http://localhost:8000/docs** pour une interface interactive.

## 🧪 Tests

```bash
# Catastrophe
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "Massive wildfire destroys homes"}'

# Non-catastrophe
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "My presentation was a total disaster lol"}'
```

Script Python de test :
```python
import requests

tweets = [
    "A massive earthquake just destroyed the city",
    "omg my exam was a disaster lol",
    "Wildfire spreading near residential area",
    "I'm drowning in assignments rn",
]

for tweet in tweets:
    r = requests.post("http://localhost:8000/predict", json={"text": tweet})
    data = r.json()
    print(f"{data['label']:20s} ({data['confidence']:.1%}) | {tweet}")
```

## ⚙️ Configuration

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| Modèle | `vinai/bertweet-base` | BERTweet pré-entraîné sur 850M tweets |
| MAX_LEN | 128 | Longueur max de tokenisation |
| EPOCHS | 5 | Nombre d'epochs de fine-tuning |
| LR | 2e-5 | Learning rate |
| BATCH_SIZE | 16 | Taille de batch |
| Loss | LabelSmoothing (ε=0.1) | Régularisation |
| Port | 8000 | Port de l'API |

## 📋 Prérequis

- Python 3.9 ou 3.10
- Credentials Kaggle (pour le téléchargement auto des données)
- ~2 Go d'espace disque (modèle + données)
- GPU optionnel (CPU suffit pour l'inférence)
