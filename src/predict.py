"""
Load a trained checkpoint and classify new DNA sequences.

The model was trained on fixed-length windows (whatever --seq_len the
checkpoint reports, e.g. 60bp for the UCI splice dataset), so every input
sequence must be exactly that length. This script validates that up front
and raises a clear error instead of letting a shape mismatch surface deep
inside PyTorch.

Usage:
    python src/predict.py --checkpoint models/cnn_best.pt --seq GGTAAGCACCTTCAAGAGAATCATCATGGGTCTTCACTTCTGCGCTCCTGTCTTAATTAGC
    python src/predict.py --checkpoint models/lstm_best.pt --csv path/to/new_seqs.csv

(That --seq example is a real, valid 60-character A/T/G/C string, not a
placeholder -- swap in your own sequence of the same length.)
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encode import encode_batch, VALID_BASES
from models import build_model


def load_model(checkpoint_path: str, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(ckpt["model_name"], seq_len=ckpt["seq_len"], num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt["model_name"], ckpt["seq_len"]


def validate_sequences(seqs, seq_len):
    """
    Raises a clear, actionable error if any sequence is the wrong length or
    contains characters outside A/T/G/C, instead of failing deep inside the
    model with a cryptic shape-mismatch or KeyError.
    """
    problems = []
    for i, s in enumerate(seqs):
        s = s.strip().upper()
        if len(s) != seq_len:
            problems.append(
                f"  [{i}] length {len(s)} != required {seq_len}: {s[:40]}{'...' if len(s) > 40 else ''}"
            )
            continue
        bad_chars = sorted(set(s) - VALID_BASES)
        if bad_chars:
            problems.append(f"  [{i}] contains invalid character(s) {bad_chars}: {s[:40]}")
    if problems:
        raise ValueError(
            f"This model was trained on sequences of exactly {seq_len} bases "
            f"(A/T/G/C only). The following input(s) don't match:\n"
            + "\n".join(problems)
            + f"\n\nTrim/pad your sequence(s) to {seq_len} characters, or pull a real "
              f"{seq_len}bp window from your data (e.g. from data/dna_sequences.csv) to test with."
        )


def predict(seqs, model, classes, model_name, seq_len, device):
    seqs = [s.strip().upper() for s in seqs]
    validate_sequences(seqs, seq_len)
    encoding = "one_hot" if model_name == "cnn" else "integer"
    X = encode_batch(seqs, mode=encoding)
    x = torch.from_numpy(X)
    x = x.float() if encoding == "one_hot" else x.long()
    x = x.to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
    results = []
    for i, seq in enumerate(seqs):
        cls = classes[preds[i].item()]
        confidence = probs[i, preds[i]].item()
        results.append((seq, cls, confidence))
    return results


def main():
    parser = argparse.ArgumentParser(description="Classify DNA sequences with a trained model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seq", action="append", help="A DNA sequence (repeatable flag)")
    parser.add_argument("--csv", help="CSV with a 'sequence' column")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, model_name, seq_len = load_model(args.checkpoint, device)

    seqs = list(args.seq) if args.seq else []
    if args.csv:
        import csv as csv_mod
        with open(args.csv) as f:
            reader = csv_mod.DictReader(f)
            seqs.extend(row["sequence"] for row in reader)

    if not seqs:
        raise SystemExit("Provide sequences via --seq or --csv.")

    results = predict(seqs, model, classes, model_name, seq_len, device)
    print(f"{'sequence':<65}{'prediction':<12}{'confidence':>10}")
    for seq, cls, conf in results:
        display_seq = seq if len(seq) <= 60 else seq[:57] + "..."
        print(f"{display_seq:<65}{cls:<12}{conf:>10.3f}")


if __name__ == "__main__":
    main()
