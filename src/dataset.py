"""
PyTorch Dataset wrapping encoded DNA sequences, plus a helper to load the
CSV produced by data/download_data.py and split it into train/val/test.
"""

import csv
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from encode import encode_batch, LabelEncoder


def load_csv(path: str) -> Tuple[List[str], List[str]]:
    seqs, labels = [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            seqs.append(row["sequence"].strip().upper())
            labels.append(row["label"].strip())
    return seqs, labels


def train_val_test_split(seqs, labels, val_frac=0.15, test_frac=0.15, seed=42):
    n = len(seqs)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]

    def subset(indices):
        return [seqs[i] for i in indices], [labels[i] for i in indices]

    return subset(train_idx), subset(val_idx), subset(test_idx)


class DNADataset(Dataset):
    """
    encoding: 'integer' (for LSTM/Transformer, uses nn.Embedding) or
              'one_hot' (for CNN, treats bases as 4 input channels)
    """

    def __init__(self, seqs: List[str], labels: List[str],
                 label_encoder: LabelEncoder, encoding: str = "integer"):
        assert len(seqs) == len(labels)
        # sequences must be equal length for batching; truncate/pad defensively
        lengths = {len(s) for s in seqs}
        if len(lengths) > 1:
            min_len = min(lengths)
            seqs = [s[:min_len] for s in seqs]

        self.X = encode_batch(seqs, mode=encoding)
        self.y = label_encoder.transform(labels)
        self.encoding = encoding

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])
        if self.encoding == "integer":
            x = x.long()
        else:
            x = x.float()
        y = torch.tensor(self.y[i], dtype=torch.long)
        return x, y
