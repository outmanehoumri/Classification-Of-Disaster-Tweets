# -*- coding: utf-8 -*-
"""add_metaphor_cell.py

Ce script corrige la définition de la variable ``mtype`` dans le notebook ``bert.ipynb``
(pour s'assurer qu'elle est bien une chaîne de caractères littérale) et insère
une nouvelle cellule de code **immédiatement après** la cellule SHAP (section 9).

La cellule ajoutée réalise l'analyse des faux‑positifs métaphoriques déjà
présentée dans le notebook, mais utilise la variable ``mtype`` pour nommer les
fichiers de sortie, ce qui garantit la cohérence avec les autres sections.

Le script est autonome – il ne nécessite aucune dépendance externe hors de la
bibliothèque standard ``json`` et fonctionne sous Windows.
"""

import json
import os

NOTEBOOK_PATH = r"c:\Users\PC\Desktop\Projet tweeter DL\bert.ipynb"

def load_notebook(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_notebook(nb, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

def ensure_mtype_literal(nb):
    """Parcourt les cellules de type ``code`` et corrige ``mtype`` s'il est
    mal défini (ex. ``mtype = bert`` sans guillemets)."""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "mtype =" in source and "'" not in source.split("mtype =")[1]:
            # Remplace la première occurrence de mtype = <value> par une chaîne
            lines = cell["source"]
            new_lines = []
            for line in lines:
                if line.lstrip().startswith("mtype =") and "'" not in line:
                    parts = line.split("=")
                    value = parts[1].strip().strip("\n")
                    new_line = f"mtype = '{value}'\n"
                    new_lines.append(new_line)
                else:
                    new_lines.append(line)
            cell["source"] = new_lines
    return nb

def find_shap_cell_index(nb):
    """Retourne l'index de la cellule qui contient le commentaire '# 9. EXPLICABILITÉ LOCALE AVEC SHAP'."""
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            if "EXPLICABILITÉ LOCALE AVEC SHAP" in source:
                return i
    return None

def build_metaphor_analysis_cell(mtype_var="mtype"):
    """Construit un dictionnaire représentant la nouvelle cellule de code.
    Il utilise la variable ``mtype`` pour le nom du fichier PNG."""
    source_lines = [
        "# =============================================================================\n",
        "# 10. ANALYSE DES FAUX POSITIFS MÉTAPHORIQUES (AUDIT DE CONTEXTE CRITIQUE)\n",
        "# =============================================================================\n",
        "print('🧪 Début de l\\'audit de contexte sur les tweets métaphoriques...')\n",
        "# Les tweets métaphoriques (ex: 'my career is on fire') contiennent des mots-clés typiques\n",
        "# de catastrophes (fire, disaster, bomb) mais dans un sens figuré (target=0).\n",
        "# Cette section évalue l\\'aptitude du modèle à décoder le contexte réel et à éviter les faux positifs.\n",
        "\n",
        "metaphorical_tweets = [\n",
        "    'My career is on fire after this terrible presentation today!',\n",
        "    'This exam was a total disaster, I am drowning in tears!',\n",
        "    'He is a real bomb, he blew everyone away with his performance!',\n",
        "    'The traffic is an absolute nightmare, I am stuck in a massive jam.'\n",
        "]\n",
        "\n",
        "try:\n",
        "    model.eval()\n",
        "    results = []\n",
        "    for tweet in metaphorical_tweets:\n",
        "        inputs = tokenizer(tweet, return_tensors='pt', truncation=True, padding=True).to(device)\n",
        "        with torch.no_grad():\n",
        "            outputs = model(**inputs)\n",
        "            prob = torch.softmax(outputs.logits, dim=-1)[0, 1].item()\n",
        "            pred_class = 1 if prob > 0.5 else 0\n",
        "        results.append({'text': tweet, 'prob': prob, 'class': pred_class})\n",
        "    \n",
        "    df_res = pd.DataFrame(results)\n",
        "    print('\\n📊 RÉSULTATS DE L\\'AUDIT DE CONTEXTE :')\n",
        "    for idx, row in df_res.iterrows():\n",
        "        status = '❌ FAUX POSITIF (Erreur)' if row['class'] == 1 else '✅ CORRECT (Non-Catastrophe)'\n",
        "        print(f\"  Tweet: '{row['text']}'\")\n",
        "        print(f\"  -\u003e Probabilité de catastrophe: {row['prob']:.2%} | Classification: {status}\\n\")\n",
        "    \n",
        "    # Tracé graphique des probabilités\n",
        "    plt.figure(figsize=(10, 5))\n",
        "    colors_graph = ['#e74c3c' if c == 1 else '#2ecc71' for c in df_res['class']]\n",
        "    bars = plt.barh(df_res['text'], df_res['prob'], color=colors_graph, edgecolor='none', height=0.5)\n",
        "    plt.axvline(x=0.5, color='#95a5a6', linestyle='--', label='Seuil de décision (50%)')\n",
        "    plt.xlim(0, 1.0)\n",
        "    plt.xlabel('Probabilité prédite (Catastrophe)', fontsize=11, fontweight='bold')\n",
        "    plt.title('🔥 AUDIT DES FAUX POSITIFS MÉTAPHORIQUES (PROBABILITÉS PRÉDITES)', fontsize=13, fontweight='bold', pad=15)\n",
        "    plt.legend()\n",
        "    plt.gca().invert_yaxis()\n",
        "    for bar in bars:\n",
        "        width = bar.get_width()\n",
        "        plt.text(width + 0.02, bar.get_y() + bar.get_height()/2, f'{width:.1%}',\n",
        "                 ha='left', va='center', fontweight='bold', color='#2c3e50')\n",
        "    plt.tight_layout()\n",
        f"    plt.savefig(f'{{{mtype_var}}}_audit_faux_positifs_metaphoriques.png', dpi=150)\n",
        "    plt.show()\n",
        "    print(f'✅ Graphique d\\'audit sauvegardé sous {{ {mtype_var} }}_audit_faux_positifs_metaphoriques.png !')\n",
        "except Exception as e:\n",
        "    print('⚠️ Erreur lors de l\\'analyse métaphorique :', e)\n"
    ]
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source_lines}

def main():
    if not os.path.exists(NOTEBOOK_PATH):
        print(f"Notebook not found at {NOTEBOOK_PATH}")
        return
    nb = load_notebook(NOTEBOOK_PATH)
    nb = ensure_mtype_literal(nb)
    shap_idx = find_shap_cell_index(nb)
    if shap_idx is None:
        print("SHAP cell not found – aborting insertion.")
        return
    # Insert after the SHAP cell (index + 1)
    new_cell = build_metaphor_analysis_cell()
    nb["cells"].insert(shap_idx + 1, new_cell)
    save_notebook(nb, NOTEBOOK_PATH)
    print("mtype corrige (si besoin) et nouvelle cellule d'analyse metaphorique inseree après SHAP.")



if __name__ == "__main__":
    main()
