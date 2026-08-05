"""
Train a DNA sequence classifier.

Usage:
    python src/train.py --model cnn --epochs 20
    python src/train.py --model lstm --epochs 20
    python src/train.py --model transformer --epochs 20 --lr 1e-3

Reads data/dna_sequences.csv (run data/download_data.py first if it doesn't exist).
Saves the best checkpoint (by validation accuracy) to models/<model>_best.pt
and prints a final test-set classification report.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import DNADataset, load_csv, train_val_test_split
from encode import LabelEncoder
from models import build_model

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CSV = os.path.join(ROOT, "data", "dna_sequences.csv")
MODELS_DIR = os.path.join(ROOT, "models")


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


def evaluate_report(model, loader, device, label_encoder: LabelEncoder):
    """Returns overall accuracy and a per-class precision/recall/f1 report (no sklearn dependency)."""
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_true.extend(y.numpy().tolist())

    n_classes = label_encoder.num_classes
    tp = np.zeros(n_classes)
    fp = np.zeros(n_classes)
    fn = np.zeros(n_classes)
    for p, t in zip(all_preds, all_true):
        if p == t:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    lines = [f"{'class':<10}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"]
    for c in range(n_classes):
        support = tp[c] + fn[c]
        precision = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) > 0 else 0.0
        recall = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        lines.append(
            f"{label_encoder.classes_[c]:<10}{precision:>10.3f}{recall:>10.3f}{f1:>10.3f}{int(support):>10d}"
        )
    accuracy = sum(1 for p, t in zip(all_preds, all_true) if p == t) / len(all_true)
    lines.append(f"\noverall accuracy: {accuracy:.4f}")
    return accuracy, "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Train a DNA sequence classifier.")
    parser.add_argument("--model", choices=["cnn", "lstm", "transformer"], default="cnn")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5, help="early stopping patience")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(MODELS_DIR, exist_ok=True)

    if not os.path.exists(args.csv):
        raise FileNotFoundError(
            f"{args.csv} not found. Run `python data/download_data.py` first."
        )

    seqs, labels = load_csv(args.csv)
    (train_seqs, train_labels), (val_seqs, val_labels), (test_seqs, test_labels) = \
        train_val_test_split(seqs, labels, seed=args.seed)

    label_encoder = LabelEncoder(labels)
    encoding = "one_hot" if args.model == "cnn" else "integer"

    train_ds = DNADataset(train_seqs, train_labels, label_encoder, encoding=encoding)
    val_ds = DNADataset(val_seqs, val_labels, label_encoder, encoding=encoding)
    test_ds = DNADataset(test_seqs, test_labels, label_encoder, encoding=encoding)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    seq_len = train_ds.X.shape[-1]
    model = build_model(args.model, seq_len=seq_len, num_classes=label_encoder.num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | params: {n_params:,} | seq_len: {seq_len} | "
          f"classes: {label_encoder.classes_} | device: {device}")
    print(f"Train/Val/Test sizes: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    epochs_without_improvement = 0
    ckpt_path = os.path.join(MODELS_DIR, f"{args.model}_best.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val_loss {val_loss:.4f} acc {val_acc:.4f} | {dt:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": args.model,
                "seq_len": seq_len,
                "classes": label_encoder.classes_,
            }, ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs).")
                break

    print(f"\nBest val accuracy: {best_val_acc:.4f}. Loading best checkpoint for test evaluation.")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    test_acc, report = evaluate_report(model, test_loader, device, label_encoder)
    print(f"\nTest accuracy: {test_acc:.4f}\n")
    print(report)
    print(f"\nSaved best model to {ckpt_path}")


if __name__ == "__main__":
    main()
