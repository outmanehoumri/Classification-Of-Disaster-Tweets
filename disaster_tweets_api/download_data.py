"""
download_data.py — Télécharge le dataset "Natural Language Processing with Disaster Tweets"
Produit : data/train.csv et data/test.csv

Stratégies de téléchargement (dans l'ordre) :
  1. kagglehub (si credentials Kaggle configurés)
  2. Téléchargement HTTP direct depuis des miroirs publics
  3. Instructions manuelles
"""

import os
import sys
import io

# Fix encodage Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import shutil
import zipfile

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# URLs miroir publiques connues pour ce dataset populaire
DIRECT_URLS = [
    # GitHub miroirs fréquemment utilisés pour ce dataset de compétition Kaggle
    "https://raw.githubusercontent.com/Kuldeep-Giri/NLP-with-Disaster-Tweets/master/train.csv",
    "https://raw.githubusercontent.com/Kuldeep-Giri/NLP-with-Disaster-Tweets/master/test.csv",
]

TRAIN_URLS = [
    "https://raw.githubusercontent.com/Kuldeep-Giri/NLP-with-Disaster-Tweets/master/train.csv",
    "https://raw.githubusercontent.com/janniec/NLP_Disasters/master/data/train.csv",
    "https://raw.githubusercontent.com/dformoso/nlp-disaster-tweets/master/data/train.csv",
]

TEST_URLS = [
    "https://raw.githubusercontent.com/Kuldeep-Giri/NLP-with-Disaster-Tweets/master/test.csv",
    "https://raw.githubusercontent.com/janniec/NLP_Disasters/master/data/test.csv",
    "https://raw.githubusercontent.com/dformoso/nlp-disaster-tweets/master/data/test.csv",
]


def download_file(urls, dest_path):
    """Essaie de télécharger un fichier depuis plusieurs URLs."""
    import requests
    for url in urls:
        try:
            print(f"  → Téléchargement depuis {url[:80]}...")
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            # Vérifier que c'est bien un CSV (contient des virgules et des lignes)
            content = r.text
            if "," in content and len(content.splitlines()) > 10:
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                with open(dest_path, "w", encoding="utf-8") as f:
                    f.write(content)
                print(f"  ✅ Sauvegardé → {dest_path}")
                return True
        except Exception as e:
            print(f"  ⚠ Échec : {e}")
    return False


def download_via_kagglehub():
    """Télécharge via kagglehub (nécessite les credentials Kaggle)."""
    import kagglehub
    path = kagglehub.competition_download("nlp-getting-started")
    print(f"  → Dataset téléchargé dans : {path}")
    return path


def copy_csvs(src_dir):
    """Copie train.csv et test.csv vers DATA_DIR."""
    os.makedirs(DATA_DIR, exist_ok=True)
    for fname in ("train.csv", "test.csv"):
        found = None
        for root, _, files in os.walk(src_dir):
            if fname in files:
                found = os.path.join(root, fname)
                break
        if found:
            dest = os.path.join(DATA_DIR, fname)
            shutil.copy2(found, dest)
            print(f"  ✅ {fname} → {dest}")
        else:
            raise FileNotFoundError(f"{fname} introuvable dans {src_dir}")


def main():
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if os.path.isfile(train_path) and os.path.isfile(test_path):
        print("✅ Les fichiers train.csv et test.csv existent déjà dans data/.")
        return

    print("📥 Téléchargement du dataset Disaster Tweets...\n")
    os.makedirs(DATA_DIR, exist_ok=True)

    # Tentative 1 : Téléchargement HTTP direct (ne nécessite pas de credentials)
    print("── Méthode 1 : Téléchargement HTTP direct ──")
    train_ok = download_file(TRAIN_URLS, train_path)
    test_ok = download_file(TEST_URLS, test_path)
    if train_ok and test_ok:
        # Vérification rapide
        import pandas as pd
        df = pd.read_csv(train_path)
        if "target" in df.columns and len(df) > 7000:
            print(f"\n✅ Dataset téléchargé avec succès ! ({len(df)} lignes)")
            return
        else:
            print("  ⚠ Fichier téléchargé invalide, on essaie une autre méthode.")
            os.remove(train_path)
            if os.path.exists(test_path):
                os.remove(test_path)

    # Tentative 2 : kagglehub
    print("\n── Méthode 2 : kagglehub ──")
    try:
        src = download_via_kagglehub()
        copy_csvs(src)
        print("✅ Téléchargement via kagglehub réussi.")
        return
    except Exception as e:
        print(f"  ⚠ kagglehub échoué : {e}")

    # Instructions manuelles
    print("\n" + "=" * 60)
    print("❌ Impossible de télécharger automatiquement le dataset.")
    print("\nVeuillez télécharger manuellement :")
    print("  1. Allez sur : https://www.kaggle.com/competitions/nlp-getting-started/data")
    print("  2. Téléchargez train.csv et test.csv")
    print(f"  3. Placez-les dans : {DATA_DIR}")
    print("\nOu bien configurez vos credentials Kaggle :")
    print("  1. Créez un compte sur kaggle.com")
    print("  2. Allez dans Settings → API → Create New Token")
    print("  3. Placez kaggle.json dans ~/.kaggle/")
    print("=" * 60)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
