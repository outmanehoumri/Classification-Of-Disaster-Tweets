"""
preprocess.py — Normalisation des tweets selon le format BERTweet.

BERTweet a été pré-entraîné avec des tweets normalisés :
  - URLs        → "HTTPURL"
  - @mentions   → "@USER"
  - Emojis      → conservés (BERTweet les comprend)
  - Espaces     → normalisés

Référence : Nguyen et al. (2020), "BERTweet: A pre-trained language model
            for English Tweets"
"""

import re


def normalize_tweet_bertweet(text: str) -> str:
    """
    Normalisation spécifique au format BERTweet.
    Compatible avec le pré-entraînement de vinai/bertweet-base.
    """
    text = str(text)
    # Remplacer URLs par le token spécial BERTweet
    text = re.sub(r'http\S+|www\S+|https\S+', 'HTTPURL', text)
    # Remplacer @mentions par le token spécial BERTweet
    text = re.sub(r'@\w+', '@USER', text)
    # Normaliser les espaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text
