"""
Downloads the UCI "Molecular Biology (Splice-junction Gene Sequences)" dataset,
a small, well-known public DNA sequence dataset (~3190 sequences, 60 bases each,
3 classes: EI, IE, N).

If the UCI servers are unreachable (e.g. no internet access), this script falls
back to generating a synthetic-but-structured DNA dataset so the rest of the
pipeline can still be run and tested end-to-end.

Usage:
    python data/download_data.py
"""

import os
import random
import urllib.request
import urllib.error

RAW_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "molecular-biology/splice-junction-gene-sequences/splice.data"
)

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(HERE, "splice.data")
CSV_PATH = os.path.join(HERE, "dna_sequences.csv")

VALID_BASES = set("ATGC")


def try_download(url: str, dest: str, timeout: int = 15) -> bool:
    try:
        print(f"Attempting download from {url} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"Saved raw data to {dest}")
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        print(f"Download failed ({e}). Will fall back to synthetic data.")
        return False


def clean_uci_splice(raw_path: str, csv_path: str) -> None:
    """
    UCI splice.data format per line:
        <class>, <instance-name>, <60-base sequence with possible ambiguity codes>
    Ambiguous IUPAC codes (N, D, S, R, etc.) exist in a handful of rows; we drop
    any sequence containing characters outside A/T/G/C to keep this a clean
    4-symbol classification problem.
    """
    rows = []
    with open(raw_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            label, _name, seq = parts[0], parts[1], parts[2].upper()
            if set(seq) <= VALID_BASES and len(seq) > 0:
                rows.append((seq, label))

    with open(csv_path, "w") as f:
        f.write("sequence,label\n")
        for seq, label in rows:
            f.write(f"{seq},{label}\n")
    print(f"Wrote {len(rows)} clean sequences to {csv_path}")


def generate_synthetic(csv_path: str, n_per_class: int = 800, seq_len: int = 60,
                        seed: int = 42) -> None:
    """
    Generates a synthetic 3-class DNA dataset with class-specific motifs
    embedded in random background sequence, so models have real signal to
    learn (not pure noise). Mirrors the shape of the UCI splice dataset
    (60bp sequences, 3 classes) for drop-in compatibility with the rest of
    the pipeline.

    Classes:
        EI - contains motif "GGTAAG" near a random position (mimics donor site)
        IE - contains motif "TTTTCAG" near a random position (mimics acceptor site)
        N  - pure random background, no motif
    """
    random.seed(seed)
    bases = "ATGC"
    motifs = {"EI": "GGTAAG", "IE": "TTTTCAG", "N": None}

    def rand_seq(length):
        return "".join(random.choice(bases) for _ in range(length))

    rows = []
    for label, motif in motifs.items():
        for _ in range(n_per_class):
            seq = list(rand_seq(seq_len))
            if motif:
                max_start = seq_len - len(motif)
                start = random.randint(0, max_start)
                seq[start:start + len(motif)] = list(motif)
            rows.append(("".join(seq), label))

    random.shuffle(rows)
    with open(csv_path, "w") as f:
        f.write("sequence,label\n")
        for seq, label in rows:
            f.write(f"{seq},{label}\n")
    print(f"Generated {len(rows)} synthetic sequences at {csv_path}")


def main():
    if try_download(RAW_URL, RAW_PATH):
        try:
            clean_uci_splice(RAW_PATH, CSV_PATH)
            return
        except Exception as e:
            print(f"Failed to parse downloaded file ({e}). Falling back to synthetic data.")
    generate_synthetic(CSV_PATH)


if __name__ == "__main__":
    main()
