"""Prepare KHS undersampling and offensive-or-hate splits from existing TSVs.

Usage: python -m preprocessing.prepare_khs_label_experiments
"""

import csv
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "korean-hate-speech"
DEST = ROOT / "presentation" / "khs_label_experiments" / "data"


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return reader.fieldnames, list(reader)


def write_tsv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path.relative_to(ROOT)} {dict(Counter(row['hate'] for row in rows))}")


def main():
    binary_labels = {"none": "False", "offensive": "False", "hate": "True"}
    broad_labels = {**binary_labels, "offensive": "True"}
    for split in ("train", "validation", "test"):
        filename = f"{split}.tsv"
        fields, binary = read_tsv(SOURCE / "preprocessed" / filename)
        _, original = read_tsv(SOURCE / "preprocessed_3class" / filename)
        restored_binary = [
            {**row, "hate": binary_labels[row["hate"]]} for row in original
        ]
        if restored_binary != binary:
            raise ValueError(f"Binary and 3-class source rows differ for {filename}")

        balanced = binary
        if split == "train":
            negatives = [i for i, row in enumerate(binary) if row["hate"] == "False"]
            positive_count = len(binary) - len(negatives)
            retained = set(random.Random(42).sample(negatives, positive_count))
            balanced = [
                row for i, row in enumerate(binary) if row["hate"] == "True" or i in retained
            ]
        broad = [{**row, "hate": broad_labels[row["hate"]]} for row in original]
        write_tsv(DEST / "undersampled" / filename, fields, balanced)
        write_tsv(DEST / "offensive_or_hate" / filename, fields, broad)


if __name__ == "__main__":
    main()
