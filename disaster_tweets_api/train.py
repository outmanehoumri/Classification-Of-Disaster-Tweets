"""
train.py — Fine-tuning de BERTweet-base sur le dataset Disaster Tweets.

Reproduit exactement la logique du notebook Fine_tuned_BERTweet_base.ipynb :
  - Modèle      : vinai/bertweet-base (AutoModelForSequenceClassification)
  - Tokenizer   : use_fast=False, normalization=True
  - Loss         : LabelSmoothingLoss (smoothing=0.1)
  - Optimiseur   : AdamW (lr=2e-5, weight_decay=0.01)
  - Scheduler    : linear warmup (10% des steps)
  - Grad clip    : max_norm=1.0
  - Epochs       : 5
  - Batch size   : 16
  - Max length   : 128
"""

import os
import sys

# Fix encodage Windows (cp1252 ne supporte pas les emojis)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

from preprocess import normalize_tweet_bertweet

# ─────────────────────────────────────────
# HYPERPARAMÈTRES (identiques au notebook)
# ─────────────────────────────────────────
BERTWEET_MODEL = "vinai/bertweet-base"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 5
LR = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "best_bertweet_model.pt")


# ─────────────────────────────────────────
# LABEL SMOOTHING LOSS (identique au notebook)
# ─────────────────────────────────────────
class LabelSmoothingLoss(torch.nn.Module):
    """
    Label Smoothing : au lieu de cibles hard [0, 1],
    on utilise des cibles soft [0.05, 0.95].
    → Évite que le modèle soit trop confiant.
    → Meilleure généralisation, surtout avec peu de données.
    """

    def __init__(self, classes=2, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.cls = classes

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth_val = self.smoothing / (self.cls - 1)
        one_hot = torch.zeros_like(pred).scatter_(1, target.unsqueeze(1), 1)
        smooth_one_hot = one_hot * confidence + (1 - one_hot) * smooth_val
        log_prob = torch.nn.functional.log_softmax(pred, dim=1)
        return -(smooth_one_hot * log_prob).sum(dim=1).mean()


# ─────────────────────────────────────────
# DATASET PYTORCH (identique au notebook)
# ─────────────────────────────────────────
class TweetDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ─────────────────────────────────────────
# BOUCLES D'ENTRAÎNEMENT / ÉVALUATION
# ─────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    model.train()
    total_loss, correct = 0, 0
    for batch in loader:
        optimizer.zero_grad()
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        lbls = batch["labels"].to(device)
        out = model(input_ids=ids, attention_mask=mask)
        loss = loss_fn(out.logits, lbls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        correct += (out.logits.argmax(1) == lbls).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)
            out = model(input_ids=ids, attention_mask=mask)
            loss = loss_fn(out.logits, lbls)
            total_loss += loss.item()
            preds = out.logits.argmax(1)
            correct += (preds == lbls).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())
    f1 = f1_score(all_labels, all_preds)
    return total_loss / len(loader), correct / len(loader.dataset), f1, all_preds, all_labels


# ─────────────────────────────────────────
# ENTRAÎNEMENT PRINCIPAL
# ─────────────────────────────────────────
def main():
    # Vérifier que les données existent
    train_csv = os.path.join(DATA_DIR, "train.csv")
    if not os.path.isfile(train_csv):
        print("❌ train.csv introuvable. Lancez d'abord : python download_data.py")
        sys.exit(1)

    # Si le modèle existe déjà, demander confirmation
    if os.path.isfile(MODEL_PATH):
        print(f"⚠ Le fichier {MODEL_PATH} existe déjà.")
        print("  Supprimez-le manuellement pour relancer l'entraînement.")
        print("  → Entraînement ignoré.")
        return

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device : {device}")

    # ── 1. Chargement des données ──
    print("📂 Chargement de train.csv...")
    train_df = pd.read_csv(train_csv)
    train_df["bertweet_text"] = train_df["text"].apply(normalize_tweet_bertweet)

    X_train, X_val, y_train, y_val = train_test_split(
        train_df["bertweet_text"].values,
        train_df["target"].values,
        test_size=0.2,
        random_state=SEED,
        stratify=train_df["target"],
    )
    print(f"  Train : {len(X_train)} | Val : {len(X_val)}")

    # ── 2. Tokenizer ──
    print("📥 Chargement du tokenizer BERTweet...")
    tokenizer = AutoTokenizer.from_pretrained(
        BERTWEET_MODEL,
        use_fast=False,
        normalization=True,
    )

    print("🔤 Encodage des données...")
    train_enc = tokenizer(
        list(X_train), max_length=MAX_LEN, padding="max_length",
        truncation=True, return_tensors="pt",
    )
    val_enc = tokenizer(
        list(X_val), max_length=MAX_LEN, padding="max_length",
        truncation=True, return_tensors="pt",
    )

    train_dataset = TweetDataset(train_enc, y_train)
    val_dataset = TweetDataset(val_enc, y_val)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 3. Modèle ──
    print("📥 Chargement du modèle BERTweet...")
    model = AutoModelForSequenceClassification.from_pretrained(
        BERTWEET_MODEL,
        num_labels=2,
        output_attentions=True,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Paramètres : {total_params:,} (~{total_params / 1e6:.0f}M)")

    # ── 4. Optimiseur + Scheduler ──
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )
    loss_fn = LabelSmoothingLoss(classes=2, smoothing=0.1)

    # ── 5. Boucle d'entraînement ──
    best_f1 = 0
    print(f"\n🚀 Entraînement BERTweet ({EPOCHS} epochs)...\n")
    for epoch in range(EPOCHS):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        val_loss, val_acc, val_f1, preds, labels = eval_epoch(model, val_loader, loss_fn, device)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  💾 Meilleur modèle sauvegardé (F1={best_f1:.4f})")

    # ── 6. Évaluation finale ──
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    _, _, f1_final, y_pred, y_true = eval_epoch(model, val_loader, loss_fn, device)

    print("\n" + "=" * 55)
    print("RÉSULTATS FINAUX — BERTweet Fine-tuned")
    print("=" * 55)
    print(classification_report(y_true, y_pred, target_names=["Non-Catastrophe", "Catastrophe"]))
    print(f"F1-Score : {f1_final:.4f}")
    print(f"\n✅ Modèle sauvegardé → {MODEL_PATH}")


if __name__ == "__main__":
    main()
