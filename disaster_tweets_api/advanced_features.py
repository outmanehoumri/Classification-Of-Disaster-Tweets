import re
from deep_translator import GoogleTranslator
from lime.lime_text import LimeTextExplainer

class AdvancedPipeline:
    def __init__(self):
        self.translator = GoogleTranslator(source='auto', target='en')
        # LIME Explainer for XAI
        self.explainer = LimeTextExplainer(class_names=['Non-Disaster', 'Disaster'])

    def translate_to_english(self, text):
        """
        Gère l'Étude Multilingue : traduit le Darija, Français, Wolof, etc. vers l'Anglais.
        """
        try:
            translated = self.translator.translate(text)
            return translated if translated else text
        except Exception as e:
            print(f"Erreur de traduction: {e}")
            return text

    def analyze_noise(self, text):
        """
        Gestion du Bruit : Détection heuristique de Spam, Sarcasme, Fake News.
        """
        noise_report = {
            "is_spam": False,
            "has_sarcasm": False,
            "fake_news_risk": "Faible",
            "flags": []
        }
        
        # Spam (trop de hashtags ou de liens)
        hashtags = len(re.findall(r'#\w+', text))
        urls = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text))
        
        if hashtags > 4 or urls > 2:
            noise_report["is_spam"] = True
            noise_report["flags"].append("Spam possible (trop de liens/hashtags)")

        # Sarcasme (heuristique basique sur la ponctuation/emojis)
        if "!" in text and "?" in text and text.isupper():
            noise_report["has_sarcasm"] = True
            noise_report["flags"].append("Sarcasme/Ironie suspecté")
            
        # Fake News (mots sensationnalistes sans source fiable)
        fake_news_keywords = ['shocking', '100% true', 'conspiracy', 'government hiding', 'miracle']
        if any(kw in text.lower() for kw in fake_news_keywords):
            noise_report["fake_news_risk"] = "Élevé"
            noise_report["flags"].append("Vocabulaire sensationnaliste (Fake News possible)")
            
        return noise_report

    def explain_prediction(self, text, predict_proba_fn):
        """
        Explicabilité (XAI) avec LIME.
        predict_proba_fn: fonction qui prend une liste de textes et retourne un array de probabilités [[p0, p1], ...]
        """
        try:
            # On demande à LIME d'expliquer le texte en utilisant la fonction de prédiction
            exp = self.explainer.explain_instance(text, predict_proba_fn, num_features=6)
            
            # Formate le résultat pour le frontend
            # exp.as_list() retourne par ex: [('fire', 0.15), ('career', -0.1)]
            explanation = [{"word": word, "weight": weight} for word, weight in exp.as_list()]
            return explanation
        except Exception as e:
            print(f"Erreur XAI LIME: {e}")
            return []

# Instance globale
advanced_pipeline = AdvancedPipeline()
