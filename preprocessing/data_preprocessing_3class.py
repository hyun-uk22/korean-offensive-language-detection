"""Preserve the original three labels and reproduce the binary experiment split.

Usage: python -m preprocessing.data_preprocessing_3class
Never changes the original data or the existing binary preprocessed directory.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from .data_preprocessing import split_dataset


ROOT = Path(__file__).resolve().parents[1]
LABEL2ID = {"none": 0, "offensive": 1, "hate": 2}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}
DEFAULT_DATA = ROOT / "korean-hate-speech" / "preprocessed_3class"


def read_original(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames
        if not {"comments", "hate"}.issubset(fields or []):
            raise ValueError(f"Missing comments/hate columns: {path}")
        rows = list(reader)
    for line, row in enumerate(rows, start=2):
        if row.get("hate") not in LABEL2ID:
            raise ValueError(f"Expected none/offensive/hate at {path}:{line}")
        if not (row.get("comments") or "").strip():
            raise ValueError(f"Empty comment at {path}:{line}")
    return fields, rows


def prepare_dataset(data_dir, output_dir, seed=42):
    """Write new splits; allow exact reruns but refuse to overwrite different data."""
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    protected = [data_dir / "labeled", data_dir / "preprocessed"]
    if any(output_dir == path or output_dir in path.parents or path in output_dir.parents
           for path in protected):
        raise ValueError("Output must be separate from original labeled and binary data")
    sources = [data_dir / "labeled" / name for name in ("train.tsv", "dev.tsv")]
    fields, train = read_original(sources[0])
    dev_fields, dev = read_original(sources[1])
    if fields != dev_fields:
        raise ValueError("Train and dev columns differ")
    merged = train + dev
    # Exactly the same row order and allocation as data_preprocessing.py.
    splits = split_dataset(merged, seed)
    datasets = {"merged": merged, **splits}
    payloads = {}
    for name, rows in datasets.items():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
        payloads[f"{name}.tsv"] = buffer.getvalue().encode("utf-8")
    metadata = {
        "split_seed": seed,
        "split_strategy": "merge_labeled_train_dev_then_shuffle_8_1_1",
        "label_mapping": LABEL2ID,
        "sources": {str(path.relative_to(data_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sources},
        "splits": {name: {"rows": len(rows), "class_counts": {
            label: Counter(row["hate"] for row in rows)[label] for label in LABEL2ID}}
                   for name, rows in datasets.items()},
    }
    payloads["split_metadata.json"] = (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for name, content in payloads.items():
        path = output_dir / name
        if path.exists() and (not path.is_file() or path.read_bytes() != content):
            raise FileExistsError(f"Refusing to overwrite different data: {path}; use a new --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        path = output_dir / name
        if not path.exists():
            path.write_bytes(content)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "korean-hate-speech")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=42, help="Data split seed, independent of the training seed")
    args = parser.parse_args()
    metadata = prepare_dataset(args.data_dir, args.output_dir, args.seed)
    for name, info in metadata["splits"].items():
        print(f"{name}: {info['rows']} rows {info['class_counts']} -> {args.output_dir / (name + '.tsv')}")


if __name__ == "__main__":
    main()
