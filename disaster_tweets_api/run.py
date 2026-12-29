"""
run.py -- Script d'orchestration.
Execute : install deps -> download data -> train -> start API.
Usage : python run.py
"""
import os, sys, subprocess

# Fix encodage Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_step(desc, cmd):
    print(f"\n{'='*60}\n  {desc}\n{'='*60}\n")
    r = subprocess.run(cmd, cwd=BASE_DIR)
    if r.returncode != 0:
        print(f"\n[ECHEC] {desc}")
        sys.exit(r.returncode)

def main():
    py = sys.executable
    print("\n" + "="*60)
    print("  DISASTER TWEETS API -- Deploiement automatique")
    print("="*60)

    run_step("[1/4] Installation des dependances",
             [py, "-m", "pip", "install", "-r",
              os.path.join(BASE_DIR, "requirements.txt"), "-q"])

    run_step("[2/4] Telechargement des donnees",
             [py, os.path.join(BASE_DIR, "download_data.py")])

    model_path = os.path.join(BASE_DIR, "best_bertweet_model.pt")
    if os.path.isfile(model_path):
        print(f"\n[OK] Modele existant : {model_path}")
    else:
        run_step("[3/4] Entrainement BERTweet",
                 [py, os.path.join(BASE_DIR, "train.py")])

    print(f"\n{'='*60}")
    print("  [4/4] Lancement de l'API")
    print(f"  URL  : http://localhost:8000")
    print(f"  Docs : http://localhost:8000/docs")
    print(f"{'='*60}\n")

    subprocess.run([py, "-m", "uvicorn", "app:app",
                    "--host", "0.0.0.0", "--port", "8000"], cwd=BASE_DIR)

if __name__ == "__main__":
    main()
