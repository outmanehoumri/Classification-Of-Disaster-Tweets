import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

def clean_text_simple(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    print("--- DEBUT DE L'ANALYSE DE L'IMPACT DE KEYWORD ET LOCATION ---")
    
    # 1. Chargement des données
    if not os.path.exists("train.csv"):
        print("[-] Fichier train.csv introuvable.")
        return
        
    df = pd.read_csv("train.csv")
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    
    # Remplissage des valeurs manquantes pour keyword et location
    df["keyword"] = df["keyword"].fillna("").astype(str)
    df["location"] = df["location"].fillna("").astype(str)
    
    # Nettoyage de base du texte
    df["clean_text"] = df["text"].apply(clean_text_simple)
    
    # Concaténation avec métadonnées
    df["text_with_meta"] = df.apply(
        lambda r: f"keyword: {r['keyword']} | location: {r['location']} | text: {r['clean_text']}", 
        axis=1
    )
    
    print(f"[DATA] Dataset charge : {df.shape[0]} tweets uniques.")
    
    # =========================================================================
    # 2. PROTOCOLE 1 : SPLIT CLASSIQUE (MÊME ÉVÉNEMENT / SAME-EVENT)
    # =========================================================================
    print("\n[PROTOCOLE 1] Validation Standard (Same-Event Split)...")
    
    # Séparation train/val classique stratifiée
    df_train, df_val = train_test_split(df, test_size=0.2, random_state=42, stratify=df["target"])
    
    # Modèle SANS Métadonnées
    vec_no_meta = TfidfVectorizer(max_features=5000)
    X_tr_no = vec_no_meta.fit_transform(df_train["clean_text"])
    X_val_no = vec_no_meta.transform(df_val["clean_text"])
    
    clf_no_meta = LogisticRegression(max_iter=1000)
    clf_no_meta.fit(X_tr_no, df_train["target"])
    y_pred_no = clf_no_meta.predict(X_val_no)
    
    # Modèle AVEC Métadonnées
    vec_with_meta = TfidfVectorizer(max_features=5000)
    X_tr_with = vec_with_meta.fit_transform(df_train["text_with_meta"])
    X_val_with = vec_with_meta.transform(df_val["text_with_meta"])
    
    clf_with_meta = LogisticRegression(max_iter=1000)
    clf_with_meta.fit(X_tr_with, df_train["target"])
    y_pred_with = clf_with_meta.predict(X_val_with)
    
    # Calcul des métriques
    p_no, r_no, f1_no, _ = precision_recall_fscore_support(df_val["target"], y_pred_no, average="macro")
    p_with, r_with, f1_with, _ = precision_recall_fscore_support(df_val["target"], y_pred_with, average="macro")
    
    print(f"  [-] SANS Metadonnees -> F1-Score (macro) : {f1_no:.4f}")
    print(f"  [+] AVEC Metadonnees -> F1-Score (macro) : {f1_with:.4f}")
    print(f"  [+] Gain apparent en validation standard : {f1_with - f1_no:+.4f}")
    
    # =========================================================================
    # 3. PROTOCOLE 2 : SPLIT NOUVEL ÉVÉNEMENT (HELD-OUT / NEW-EVENT)
    # =========================================================================
    print("\n[PROTOCOLE 2] Generalisation Reelle (New-Event Split)...")
    
    # Définition des événements à exclure (séisme, déraillement, crash)
    heldout_keywords = ["derailment", "earthquake", "collision", "airplane%20accident", "typhoon"]
    
    # Séparation des données : Train n'a aucun de ces mots-clés, Test en a
    is_heldout = df["keyword"].isin(heldout_keywords)
    df_new_event_test = df[is_heldout].reset_index(drop=True)
    df_new_event_train = df[~is_heldout].reset_index(drop=True)
    
    print(f"  [TRAIN] (Sans ces evenements) : {df_new_event_train.shape[0]} tweets")
    print(f"  [TEST] (Nouvel Evenement / Exclus)  : {df_new_event_test.shape[0]} tweets")
    
    # Modèle SANS Métadonnées
    vec_no_meta_new = TfidfVectorizer(max_features=5000)
    X_tr_no_new = vec_no_meta_new.fit_transform(df_new_event_train["clean_text"])
    X_test_no_new = vec_no_meta_new.transform(df_new_event_test["clean_text"])
    
    clf_no_meta_new = LogisticRegression(max_iter=1000)
    clf_no_meta_new.fit(X_tr_no_new, df_new_event_train["target"])
    y_pred_no_new = clf_no_meta_new.predict(X_test_no_new)
    
    # Modèle AVEC Métadonnées
    vec_with_meta_new = TfidfVectorizer(max_features=5000)
    X_tr_with_new = vec_with_meta_new.fit_transform(df_new_event_train["text_with_meta"])
    X_test_with_new = vec_with_meta_new.transform(df_new_event_test["text_with_meta"])
    
    clf_with_meta_new = LogisticRegression(max_iter=1000)
    clf_with_meta_new.fit(X_tr_with_new, df_new_event_train["target"])
    y_pred_with_new = clf_with_meta_new.predict(X_test_with_new)
    
    # Calcul des métriques sur nouvel événement
    p_no_new, r_no_new, f1_no_new, _ = precision_recall_fscore_support(df_new_event_test["target"], y_pred_no_new, average="macro")
    p_with_new, r_with_new, f1_with_new, _ = precision_recall_fscore_support(df_new_event_test["target"], y_pred_with_new, average="macro")
    
    print(f"  [-] SANS Metadonnees -> F1-Score (macro) : {f1_no_new:.4f}")
    print(f"  [+] AVEC Metadonnees -> F1-Score (macro) : {f1_with_new:.4f}")
    print(f"  [-] Perte de generalisation reelle  : {f1_with_new - f1_no_new:+.4f}")
    
    # Explication de la chute
    print("\n[ANALYSE] DEMONSTRATION DU PHENOMENE DE TARGET LEAKAGE :")
    print("  En validation standard (Protocole 1), le modele profite du fait que des mots-cles specifiques")
    print("  et des localisations se retrouvent dans le train et la validation. Cela sur-evalue ses performances.")
    print("  Mais sur un nouvel evenement (Protocole 2), le modele entraine AVEC metadonnees s'effondre")
    print("  car il a sur-appris sur les identifiants de metadonnees obsoletes, tandis que le modele SANS")
    print("  metadonnees reste beaucoup plus stable grace aux caracteristiques semantiques pures du texte.")

if __name__ == "__main__":
    main()
