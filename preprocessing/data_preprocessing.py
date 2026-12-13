"""Merge labeled Korean HateSpeech data and randomly split it 8:1:1.

Run from the project root: python -m preprocessing.data_preprocessing
Original labeled files are retained so repeated runs produce the same split.
The original unlabeled test file is deleted only after outputs are written.
"""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path


def read_dataset(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames
        if not fields or "comments" not in fields or "hate" not in fields:
            raise ValueError(f"Missing comments/hate columns: {path}")
        rows = list(reader)
    mapping = {"none": "False", "offensive": "False", "hate": "True"}
    for line, row in enumerate(rows, start=2):
        label = (row.get("hate") or "").strip().lower()
        if label not in mapping:
            raise ValueError(f"Unexpected hate label at {path}:{line}: {label!r}")
        row["hate"] = mapping[label]
    return fields, rows


def split_dataset(rows, seed):
    if len(rows) < 10:
        raise ValueError("At least 10 rows are required for an 8:1:1 split")
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)

    # Allocate integer counts by largest remainder (train:test:validation=8:1:1).
    weights = (8, 1, 1)
    sizes = [len(rows) * weight // 10 for weight in weights]
    order = sorted(range(3), key=lambda i: len(rows) * weights[i] % 10,
                   reverse=True)
    for index in order[:len(rows) - sum(sizes)]:
        sizes[index] += 1
    train_end = sizes[0]
    test_end = train_end + sizes[1]
    partitions = (indices[:train_end], indices[train_end:test_end], indices[test_end:])
    # Every source row is assigned once, including identical source records.
    assigned = [index for partition in partitions for index in partition]
    if len(assigned) != len(rows) or len(set(assigned)) != len(rows):
        raise RuntimeError("Split lost or reused source rows")
    return {
        name: [rows[index] for index in partition]
        for name, partition in zip(("train", "test", "validation"), partitions)
    }


def write_dataset(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "korean-hate-speech")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = (args.output_dir or data_dir / "preprocessed").resolve()
    fields, rows = read_dataset(data_dir / "labeled" / "train.tsv")
    validation_fields, validation = read_dataset(data_dir / "labeled" / "dev.tsv")
    if fields != validation_fields:
        raise ValueError("Train and validation columns differ")
    merged = rows + validation
    splits = split_dataset(merged, args.seed)
    outputs = {"merged": merged, **splits}

    # Prevent custom output paths from overwriting either input file.
    inputs = {data_dir / "labeled" / name for name in ("train.tsv", "dev.tsv")}
    if any(output_dir / f"{name}.tsv" in inputs for name in outputs):
        raise ValueError("Output directory must not overwrite the original labeled data")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in outputs.items():
        path = output_dir / f"{name}.tsv"
        write_dataset(path, fields, split)
        with path.open(encoding="utf-8", newline="") as handle:
            written = list(csv.DictReader(handle, delimiter="\t"))
        if written != split:
            raise RuntimeError(f"Output verification failed: {path}")
        counts = Counter(row["hate"] for row in split)
        print(f"{name}: {len(split)} rows "
              f"(False={counts['False']}, True={counts['True']}) -> {path}")

    unlabeled_test = data_dir / "test.no_label.tsv"
    if unlabeled_test.exists():
        unlabeled_test.unlink()
        print(f"Deleted: {unlabeled_test}")


if __name__ == "__main__":
    main()
