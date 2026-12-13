"""Convert K-HATERS JSONL to TSV without changing the original four classes.

Usage: python -m preprocessing.data_preprocessing_khaters
Retains all rows, annotations and official splits, including empty comments.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "khaters" / "raw"
DEFAULT_OUTPUT = ROOT / "data" / "khaters" / "fourclass"
LABELS = ("normal", "offensive", "L1_hate", "L2_hate")
SPLIT_FILES = {"train": "train.jsonl", "validation": "val.jsonl", "test": "test.jsonl"}
ANNOTATION_FIELDS = ["target_label", "offensiveness_rationale", "target_rationale"]
FIELDS = ["comments", "hate", *ANNOTATION_FIELDS]


def prepare_dataset(data_dir=DEFAULT_RAW, output_dir=DEFAULT_OUTPUT):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    for protected in (data_dir, ROOT / "korean-hate-speech"):
        if output_dir == protected or output_dir in protected.parents or protected in output_dir.parents:
            raise ValueError("Output must not overlap original K-HATERS or Korean HateSpeech data")
    sources, summaries, payloads = {}, {}, {}
    for split, filename in SPLIT_FILES.items():
        source = data_dir / filename
        sources[filename] = hashlib.sha256(source.read_bytes()).hexdigest()
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        counts, empty_rows = Counter(), []
        source_rows = 0
        with source.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                row = json.loads(line)
                text, label = row.get("text"), row.get("label")
                if not isinstance(text, str) or label not in LABELS:
                    raise ValueError(f"Expected text and a known K-HATERS label at {source}:{line_number}")
                if any(field not in row for field in ANNOTATION_FIELDS):
                    raise ValueError(f"Missing original annotation fields at {source}:{line_number}")
                source_rows += 1
                counts[label] += 1
                if not text.strip():
                    empty_rows.append(line_number)
                writer.writerow({"comments": text, "hate": label,
                                 **{field: json.dumps(row[field], ensure_ascii=False) for field in ANNOTATION_FIELDS}})
        if not source_rows:
            raise ValueError(f"Empty source: {source}")
        payloads[output_dir / f"{split}.tsv"] = buffer.getvalue().encode("utf-8")
        summaries[split] = {
            "source_file": filename, "source_rows": source_rows, "rows": source_rows,
            "class_counts": {label: counts[label] for label in LABELS},
            "retained_empty_text_lines": empty_rows, "excluded_rows": [],
        }
    metadata = {
        "dataset": "humane-lab/K-HATERS", "source_format": "original_jsonl",
        "split_strategy": "official_splits_preserved", "split_seed": None,
        "labels": list(LABELS), "label_policy": "original_four_classes_unchanged",
        "sources": sources, "fields": FIELDS, "json_encoded_fields": ANNOTATION_FIELDS,
        "splits": summaries,
    }
    payloads[output_dir / "split_metadata.json"] = (
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Check every output before writing any file. Exact reruns are safe.
    for path, content in payloads.items():
        if path.exists() and (not path.is_file() or path.read_bytes() != content):
            raise FileExistsError(f"Refusing to overwrite different data: {path}; use a new --output-dir")
    for path, content in payloads.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_RAW, help="Folder containing original train/val/test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Four-class TSV folder")
    args = parser.parse_args()
    metadata = prepare_dataset(args.data_dir, args.output_dir)
    for split, stats in metadata["splits"].items():
        print(f"{split}.tsv: {stats['rows']} rows {stats['class_counts']} "
              f"(retained empty comments: {len(stats['retained_empty_text_lines'])})")
    print(f"Saved: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
