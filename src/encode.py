"""
Utilities for turning raw A/T/G/C DNA strings into numerical tensors.

Two encodings are provided:
  - integer encoding: each base -> an int in [0, 3], used as input to an
    nn.Embedding layer (good for LSTM/Transformer).
  - one-hot encoding: each base -> a length-4 one-hot vector, used as
    input to a 1D-CNN treating the sequence as a 4-channel signal.
"""

from typing import List, Sequence, Tuple
import numpy as np

BASE_TO_IDX = {"A": 0, "T": 1, "G": 2, "C": 3}
IDX_TO_BASE = {v: k for k, v in BASE_TO_IDX.items()}
NUM_BASES = 4
VALID_BASES = set(BASE_TO_IDX.keys())


def integer_encode(seq: str) -> np.ndarray:
    """'ATGC' -> array([0, 1, 2, 3])"""
    return np.array([BASE_TO_IDX[b] for b in seq], dtype=np.int64)


def one_hot_encode(seq: str) -> np.ndarray:
    """'ATGC' -> shape (4, len(seq)) one-hot, channel-first for Conv1d."""
    arr = np.zeros((NUM_BASES, len(seq)), dtype=np.float32)
    for i, b in enumerate(seq):
        arr[BASE_TO_IDX[b], i] = 1.0
    return arr


def encode_batch(seqs: Sequence[str], mode: str = "integer") -> np.ndarray:
    """
    Encodes a batch of equal-length sequences.
    mode='integer' -> shape (N, L)
    mode='one_hot' -> shape (N, 4, L)
    """
    if mode == "integer":
        return np.stack([integer_encode(s) for s in seqs])
    elif mode == "one_hot":
        return np.stack([one_hot_encode(s) for s in seqs])
    else:
        raise ValueError(f"Unknown mode: {mode}")


class LabelEncoder:
    """Simple string-label <-> int encoder, sklearn-free."""

    def __init__(self, labels: Sequence[str]):
        self.classes_: List[str] = sorted(set(labels))
        self._to_idx = {c: i for i, c in enumerate(self.classes_)}

    def transform(self, labels: Sequence[str]) -> np.ndarray:
        return np.array([self._to_idx[l] for l in labels], dtype=np.int64)

    def inverse_transform(self, idxs: Sequence[int]) -> List[str]:
        return [self.classes_[i] for i in idxs]

    @property
    def num_classes(self) -> int:
        return len(self.classes_)
