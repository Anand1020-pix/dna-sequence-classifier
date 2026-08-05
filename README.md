# DNA Sequence Classifier

Classify DNA sequences (A, T, G, C) into biologically meaningful categories using CNN, LSTM, and Transformer architectures in PyTorch.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Overview

This project tackles **splice-site prediction**: given a 60-base-pair window of DNA, predict whether it marks an **exon→intron (EI)** boundary, an **intron→exon (IE)** boundary, or **neither (N)**. It mirrors the UCI "Molecular Biology (Splice-junction Gene Sequences)" dataset — a small, well-known, publicly available benchmark for this exact problem.

The interesting part is the representation learning: turning a 4-letter alphabet into inputs three different architectures can learn from, and comparing how each one picks up on short sequence motifs (like `GGTAAG`, the canonical donor splice-site signal) versus longer-range dependencies.

## Table of contents

- [Project structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Extending this project](#extending-this-project)
- [License](#license)

## Project structure

```
dna-sequence-classifier/
├── data/
│   └── download_data.py     # fetches UCI splice dataset, falls back to a
│                             # synthetic-but-motif-structured dataset if
│                             # offline (produces dna_sequences.csv)
├── src/
│   ├── encode.py             # one-hot / integer encoding of A/T/G/C
│   ├── dataset.py            # PyTorch Dataset + train/val/test split
│   ├── models.py             # DNACNN, DNALSTM, DNATransformer
│   ├── train.py              # training loop, checkpointing, eval report
│   ├── predict.py            # run inference on new sequences
│   └── make_example_csv.py   # samples real sequences for testing predict.py
├── examples/                 # sample_sequences.csv (created on demand)
├── models/                   # saved checkpoints (created after training)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/Anand1020-pix/dna-sequence-classifier.git
cd dna-sequence-classifier
pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch 2.0+. Runs fine on CPU; a GPU just speeds up the Transformer.

## Usage

### 1. Get data

```bash
python data/download_data.py
```

Downloads the real UCI splice-junction dataset. If your network can't reach `archive.ics.uci.edu` (e.g. a sandboxed CI environment), it automatically falls back to a synthetic dataset of the same shape (3 classes, 60bp sequences) with real embedded motifs (`GGTAAG` for EI, `TTTTCAG` for IE), so the pipeline still runs and produces meaningful, learnable results. Either way you get `data/dna_sequences.csv` with `sequence,label` columns.

To use your own dataset, just produce a CSV with those two column names — everything downstream works with any DNA classification dataset, not just splice sites.

### 2. Train

```bash
python src/train.py --model cnn         --epochs 30
python src/train.py --model lstm        --epochs 40
python src/train.py --model transformer --epochs 40
```

Each run:
- one-hot encodes sequences for the CNN, integer-encodes for LSTM/Transformer
- splits data 70/15/15 train/val/test
- trains with Adam + cross-entropy, early stopping on validation accuracy
- saves the best checkpoint to `models/<model>_best.pt`
- prints a per-class precision/recall/F1 report on the held-out test set

Flags: `--csv`, `--batch_size`, `--lr`, `--patience`, `--seed`.

### 3. Predict on new sequences

The model expects sequences of exactly the length it was trained on (60bp
for the splice dataset) and validates this up front, giving a clear error
if a sequence is the wrong length or contains non-A/T/G/C characters.

Quickest way to try it — sample some real sequences straight from your
dataset (with true labels kept alongside so you can eyeball accuracy):

```bash
python src/make_example_csv.py --n 10
python src/predict.py --checkpoint models/cnn_best.pt --csv examples/sample_sequences.csv
```

Or classify a sequence of your own (must be a real 60bp A/T/G/C string —
an arbitrary motif dropped into a random background won't necessarily
match the class you expect, since the model has learned the *position* of
the signal within the window, not just its presence):

```bash
python src/predict.py --checkpoint models/cnn_best.pt --seq <your-60bp-sequence>
python src/predict.py --checkpoint models/cnn_best.pt --csv path/to/your_own_sequences.csv
```

Example output from the trained CNN on a batch of real sampled sequences:

```
sequence                                                         prediction  confidence
TGTGCTGACCGCCTGCTGACTGCCTTGCAGGTGAAATTGCCCTGTGGTCCTTGGTGGTCC     IE               0.668
CAGGCTGGGGCAGCATTGAACCAGAGGAGTGTACGCCTGGGCCAGATGGTGCAGCCGGGA     EI               0.988
AAAAATAATAATAAATAAATAAATTTTAAAAACCCTGAATGCCACGGAAGCCGCCATGGC     N                1.000
GTATACGTGGCAATGCGTTGCTGGGTTATTTTAATCATTCTAGGCATCGTTTTCCTCCTT     N                1.000
CAGTGAACGACGGAGGCTGTATCCCCCGAGGTAACAGTGCCTGAGGCGCGGGAGGAGGCG     EI               0.998
AGCATTGGCAGGAGGGGCAAGGTGGAACAGGTGAGGAACTCTAGCGTACTCTTCCTGGGA     EI               0.999
TTCTATGTCTTGGGTCTCTTCTGGCTGCTCTTTGCCTCTGTGGTCCTCATCCTGCTGCTG     N                0.999
GTAGATTTTATCAGACTGAAGAGCTATTGTGTGAGTATATTTAATATATGATTCTTTTTA     EI               0.992
GGCGCCCGTGCTCACACGTCCTCCCGGCAGAGAGCTGCGTGACCGAGCCCGAGTGCCGCG     IE               0.995
TTCAGTGGCAGTGGGTCTGGGACAGACTTCACTCTCACCATCAGCAGACTGGAGCCTGAA     N                1.000
```

Most predictions are made with very high confidence (>0.98), with the model
appropriately less certain on the one more ambiguous case (0.668) — the kind
of calibration you'd want to see rather than blanket overconfidence.

## Models

All three share one interface — `build_model(name, seq_len, num_classes)` in `src/models.py` — so adding a fourth architecture just means adding a class and one `elif` branch.

| Model | Input encoding | What it's good at |
|---|---|---|
| **CNN** (`DNACNN`) | one-hot, 4 channels | Local motif / k-mer detection (e.g. splice-site consensus sequences). Fast to train, typically the strongest baseline on motif-driven tasks. |
| **LSTM** (`DNALSTM`) | integer + embedding | Longer-range positional/order dependencies via a bidirectional LSTM. |
| **Transformer** (`DNATransformer`) | integer + embedding | Self-attention over the whole sequence with a learned CLS-token pool. Needs more data/epochs than CNN/LSTM to shine but scales better to longer sequences. Included as the optional third architecture. |

## Results

Trained on the real UCI splice-junction dataset (3,175 sequences after removing
the handful with ambiguous IUPAC codes; 70/15/15 train/val/test split, Adam,
early stopping on validation accuracy):

| Model | Test Accuracy | Macro F1 | Params | Epochs to converge |
|---|---|---|---|---|
| CNN | 0.966 | 0.961 | 240,323 | 3 (early stop @ 8) |
| LSTM | 0.880 | 0.880 | 158,083 | 21 (early stop @ 26) |
| Transformer | 0.933 | 0.930 | 67,587 | 27 (early stop @ 32) |

Per-class breakdown (precision / recall / F1):

| Model | EI | IE | N |
|---|---|---|---|
| CNN | 0.978 / 0.931 / 0.954 | 0.916 / 0.973 / 0.944 | 0.986 / 0.986 / 0.986 |
| LSTM | 0.879 / 0.861 / 0.870 | 0.907 / 0.866 / 0.886 | 0.868 / 0.900 / 0.884 |
| Transformer | 0.934 / 0.889 / 0.911 | 0.922 / 0.946 / 0.934 | 0.938 / 0.955 / 0.946 |

**Takeaway**: the CNN wins by a clear margin here and converges fastest —
splice-site signal is dominated by short local motifs (the canonical `GGTAAG`
donor / `AG` acceptor consensus), which is exactly what convolutional filters
are built to pick up. The Transformer closes most of the gap with global
self-attention but needs ~10x more epochs to get there. The LSTM lags both,
consistent with recurrent models being slower to learn fixed-position local
patterns than architectures with an explicit local (CNN) or global
(attention) receptive field.

Reproduce with:
```bash
python data/download_data.py
python src/train.py --model cnn         --epochs 30
python src/train.py --model lstm        --epochs 40
python src/train.py --model transformer --epochs 40
```

## Extending this project

- Swap in real genomic data (e.g. Kaggle's "DNA Sequence Dataset" or NCBI) — just match the `sequence,label` CSV format.
- Add k-mer frequency features as an additional CNN input channel.
- Support variable-length sequences with padding + attention masks for the Transformer.
- Add a confusion matrix / ROC curve to `train.py`'s evaluation report.
- Try pretrained genomic embeddings (e.g. DNABERT) as a fourth model.

## License

[MIT](LICENSE)
