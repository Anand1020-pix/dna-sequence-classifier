"""
Samples a handful of real sequences from data/dna_sequences.csv (with their
true labels kept alongside for reference) and writes them to
examples/sample_sequences.csv, so predict.py has real data to run on instead
of made-up test strings.

Run this after data/download_data.py. Useful for a quick sanity check that
predict.py's --csv path works end to end.

Usage:
    python src/make_example_csv.py
    python src/make_example_csv.py --n 10 --csv data/dna_sequences.csv
"""

import argparse
import csv
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CSV = os.path.join(ROOT, "data", "dna_sequences.csv")
DEFAULT_OUT = os.path.join(ROOT, "examples", "sample_sequences.csv")


def main():
    parser = argparse.ArgumentParser(description="Sample real sequences for testing predict.py.")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Source dataset CSV")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Where to write the sample")
    parser.add_argument("--n", type=int, default=10, help="How many sequences to sample")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"{args.csv} not found. Run `python data/download_data.py` first.")

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))

    random.seed(args.seed)
    sample = random.sample(rows, min(args.n, len(rows)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        # keep the true label as a reference column; predict.py only reads 'sequence'
        writer = csv.DictWriter(f, fieldnames=["sequence", "true_label"])
        writer.writeheader()
        for row in sample:
            writer.writerow({"sequence": row["sequence"], "true_label": row["label"]})

    print(f"Wrote {len(sample)} real sample sequences to {args.out}")
    print("The 'true_label' column is just for you to compare against predict.py's output "
          "-- predict.py itself only reads the 'sequence' column.")


if __name__ == "__main__":
    main()
